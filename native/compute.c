#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
typedef struct {
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice gpu;
    uint32_t bytes;
    VkBuffer local_buffer;
    VkDeviceMemory local_memory;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[16];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    VkCommandBuffer cmd;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} Compute;

void hm_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        vkDestroyBuffer(c->device, c->local_buffer, NULL);
        vkFreeMemory(c->device, c->local_memory, NULL);
        vkDestroyBuffer(c->device, c->buffer, NULL);
        vkFreeMemory(c->device, c->memory, NULL);
        vkDestroyDevice(c->device, NULL);
    }
    vkDestroyInstance(c->instance, NULL);
    free(c);
}

int hm_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    if (c->pipeline_count == 16) return VK_ERROR_TOO_MANY_OBJECTS;
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main"}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)
int hm_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length) {
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    CHECK(vkCreateInstance(&instance, NULL, &c->instance));
    uint32_t n = 0, family = 0;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &n, NULL));
    if (!n) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    VkPhysicalDevice *devices = calloc(n, sizeof(*devices));
    if (!devices) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    rc = vkEnumeratePhysicalDevices(c->instance, &n, devices);
    VkPhysicalDevice gpu = devices[0];
    free(devices);
    if (rc != VK_SUCCESS) goto fail;
    c->gpu = gpu;
    c->bytes = bytes;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    memcpy(c->name, props.deviceName, sizeof(c->name));
    if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
    VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
    if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
    while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
    free(families);
    if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    float priority = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
    CHECK(vkCreateDevice(gpu, &di, NULL, &c->device));
    vkGetDeviceQueue(c->device, family, 0, &c->queue);
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           (mem.memoryTypes[i].propertyFlags & flags) != flags)) ++i;
    for (uint32_t j = i; j < mem.memoryTypeCount; ++j) {
        if ((req.memoryTypeBits & (1u << j)) && (mem.memoryTypes[j].propertyFlags &
                (flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) == (flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            i = j;
            break;
        }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->memory));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    VkDescriptorSetLayoutBinding binding = {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1, .pBindings = &binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(hm_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    hm_free(c);
    return rc;
}

void *hm_mapped(Compute *c) { return c->mapped; }
const char *hm_device_name(Compute *c) { return c->name; }

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void hm_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void hm_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
int hm_upload(Compute *c) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {0, 0, c->bytes};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

void hm_input(Compute *c, uint32_t offset, uint32_t bytes) {
    VkBufferCopy copy = {offset, offset, bytes};
    vkCmdCopyBuffer(c->cmd, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void hm_output(Compute *c, uint32_t offset, uint32_t bytes) {
    VkBufferCopy copy = {offset, offset, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

int hm_finish(Compute *c) {
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(c->cmd);
}

int hm_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}
