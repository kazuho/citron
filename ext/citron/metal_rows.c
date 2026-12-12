#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "bindings.h"

enum { BLOCK = 4096, WAYS = 4 };
typedef struct {
    uint32_t key, age;
    char data[];
} Entry;
typedef struct {
    off_t block;
    unsigned dest, start, len;
} Request;
typedef struct {
    int fd, error;
    Request *start, *end;
    char *out;
} Read;

static int by_block(const void *x, const void *y) {
    off_t a = ((const Request *)x)->block, b = ((const Request *)y)->block;
    return (a > b) - (a < b);
}

// No Ruby API calls on dispatch workers. Requests sharing a disk block
// share a single read, even when a row spans a block boundary.
static void read_block(void *ctx, size_t index) {
    Read *r = (Read *)ctx + index;
    char buf[BLOCK] __attribute__((aligned(BLOCK)));
    ssize_t n;
    do {
        n = pread(r->fd, buf, BLOCK, r->start->block);
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
        r->error = errno;
        return;
    }
    for (Request *q = r->start; q < r->end; q++) {
        if (q->start + q->len > n) {
            r->error = EIO;
            return;
        }
        memcpy(r->out + q->dest, buf + q->start, q->len);
    }
}

static Entry *lookup(char *base, unsigned stride, size_t sets, uint32_t id) {
    Entry *victim = NULL;
    base += ((id * 2654435761u) % sets) * stride * WAYS;
    for (unsigned i = 0; i < WAYS; i++) {
        Entry *e = (Entry *)(base + i * stride);
        if (e->key == id + 1)
            return e;
        if (!victim || e->age < victim->age)
            victim = e;
    }
    return victim;
}

static VALUE gather(VALUE klass, VALUE file, VALUE offset, VALUE bytes, VALUE rows, VALUE cache, VALUE ids) {
    int fd = NUM2INT(file);
    size_t origin = NUM2SIZET(offset);
    unsigned width = NUM2UINT(bytes), limit = NUM2UINT(rows);
    StringValue(cache);
    StringValue(ids);
    if (width == 0 || width > BLOCK || width % 4 || RSTRING_LEN(ids) % 4 || RSTRING_LEN(ids) > 65536 ||
        origin > INT64_MAX - (uint64_t)limit * width || cache == ids)
        rb_raise(rb_eArgError, "invalid row layout");
    unsigned stride = sizeof(Entry) + width, count = RSTRING_LEN(ids) / 4;
    size_t sets = RSTRING_LEN(cache) / (stride * WAYS);
    if (!sets)
        rb_raise(rb_eArgError, "row cache too small");
    if (fcntl(fd, F_NOCACHE, 1) < 0)
        rb_sys_fail("F_NOCACHE");
    VALUE output = rb_str_new(NULL, count * width);
    VALUE storage, work;
    Request *req = RB_ALLOCV_N(Request, storage, 2 * count);
    Read *reads = RB_ALLOCV_N(Read, work, 2 * count);
    rb_str_modify(cache);
    char *base = RSTRING_PTR(cache), *out = RSTRING_PTR(output);
    const uint32_t *keys = (const uint32_t *)RSTRING_PTR(ids);
    unsigned misses = 0;
    for (unsigned i = 0; i < count; i++) {
        if (keys[i] >= limit)
            rb_raise(rb_eRangeError, "invalid embedding row");
        Entry *e = lookup(base, stride, sets, keys[i]);
        if (e->key == keys[i] + 1) {
            memcpy(out + i * width, e->data, width);
            continue;
        }
        off_t pos = origin + (uint64_t)keys[i] * width;
        unsigned start = pos % BLOCK, n = width < BLOCK - start ? width : BLOCK - start;
        req[misses++] = (Request){pos - start, i * width, start, n};
        if (n < width)
            req[misses++] = (Request){pos + n, i * width + n, 0, width - n};
    }
    qsort(req, misses, sizeof(*req), by_block);
    unsigned nr = 0;
    for (unsigned i = 0; i < misses;) {
        unsigned first = i++;
        while (i < misses && req[i].block == req[first].block)
            i++;
        reads[nr++] = (Read){fd, 0, req + first, req + i, out};
    }
    if (nr)
        dispatch_apply_f(nr, DISPATCH_APPLY_AUTO, reads, read_block);
    for (unsigned i = 0; i < nr; i++)
        if (reads[i].error)
            rb_syserr_fail(reads[i].error, "reading embedding block");
    // Update after gathering so a colliding miss cannot evict a later hit.
    for (unsigned i = 0; i < count; i++) {
        Entry *e = lookup(base, stride, sets, keys[i]);
        if (e->key != keys[i] + 1) {
            memcpy(e->data, out + i * width, width);
            e->key = keys[i] + 1;
        }
        e->age = (uint32_t)(clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1000000);
    }
    RB_ALLOCV_END(work);
    RB_ALLOCV_END(storage);
    return output;
}

void citron_init_rows(VALUE citron) {
    rb_define_singleton_method(rb_const_get(citron, rb_intern("MetalDevice")), "rows", gather, 6);
}
