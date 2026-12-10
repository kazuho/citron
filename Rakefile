require 'etc'
require 'rbconfig'

JOBS = ENV.fetch('JOBS', [Etc.nprocessors, 8].min).to_s
NATIVE_BUILD = 'build/citron-native'
LLAMA_SRC = 'vendor/llama.cpp'
LLAMA_BUILD = File.expand_path(ENV.fetch('LLAMA_BUILD', 'build/llama-vulkan'))

task :submodule do
  abort 'Initialize llama.cpp with git submodule update --init' unless File.file?("#{LLAMA_SRC}/CMakeLists.txt")
end

desc 'Build the Ruby extension with statically linked llama.cpp and ggml'
task native: :submodule do
  headers = ENV.fetch('RUBY_HEADER_DIR', RbConfig::CONFIG.fetch('rubyhdrdir'))
  arch_headers = ENV.fetch('RUBY_ARCH_HEADER_DIR', RbConfig::CONFIG.fetch('rubyarchhdrdir'))
  abort "Install the development headers for Ruby #{RUBY_VERSION}" unless File.file?("#{headers}/ruby.h") &&
    File.file?("#{arch_headers}/ruby/config.h")
  sh 'cmake', '-S', 'ext/citron', '-B', NATIVE_BUILD, '-DCMAKE_BUILD_TYPE=Release',
     "-DRUBY_HEADER_DIR=#{headers}", "-DRUBY_ARCH_HEADER_DIR=#{arch_headers}",
     "-DRUBY_DLEXT=#{RbConfig::CONFIG.fetch('DLEXT')}"
  sh 'cmake', '--build', NATIVE_BUILD, '--parallel', JOBS, '--target', 'citron_native'
end

desc 'Compile Vulkan shaders and quantization tables'
task shaders: :submodule do
  sh 'make', '-f', 'ext/citron/shaders.mk', '-j', JOBS, 'all'
end

desc 'Build Citron'
task compile: [:native, :shaders]
task default: :compile

desc 'Build the optional HIP compute-unit diagnostic'
task :hip do
  sh 'make', '-f', 'ext/citron/shaders.mk', 'build/bench-cu-split'
end

desc 'Build the optional llama.cpp Vulkan comparison tools (LLAMA_BUILD can select an existing build)'
task reference: :submodule do
  unless ENV.key?('LLAMA_BUILD')
    sh 'cmake', '-S', LLAMA_SRC, '-B', LLAMA_BUILD, '-DCMAKE_BUILD_TYPE=Release',
       '-DBUILD_SHARED_LIBS=ON', '-DGGML_VULKAN=ON', '-DLLAMA_BUILD_TESTS=OFF',
       '-DLLAMA_BUILD_EXAMPLES=ON', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_BUILD_APP=OFF'
    sh 'cmake', '--build', LLAMA_BUILD, '--parallel', JOBS, '--target', 'llama-debug', 'llama-completion', 'llama-server'
  end
  mkdir_p 'build'
  libdir = File.join(LLAMA_BUILD, 'bin')
  cxx = [ENV.fetch('CXX', 'c++'), '-O2', "-I#{LLAMA_SRC}/include", "-I#{LLAMA_SRC}/ggml/include"]
  libs = ["-L#{libdir}", "-Wl,-rpath,#{libdir}"]
  sh(*cxx, 'tools/reference-logits.cpp', '-o', 'build/reference-logits', *libs, '-lllama', '-lggml', '-lggml-base')
  sh(*cxx, 'tools/bench-matvec.cpp', '-o', 'build/bench-matvec', *libs, '-lggml-vulkan', '-lggml-base')
end

desc 'Test the Ruby/native interface'
task test: :native do
  ruby 'test/native_test.rb'
end
