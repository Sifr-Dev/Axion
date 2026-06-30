#include <stdexcept>

#include "axion/backend.h"

namespace axion {

std::unique_ptr<Backend> make_cpu_backend(Precision p);
#ifdef AXION_CUDA
std::unique_ptr<Backend> make_cuda_backend(Precision p);
#endif

std::unique_ptr<Backend> make_backend(Precision p, bool gpu) {
  if (!gpu) return make_cpu_backend(p);
#ifdef AXION_CUDA
  if (!cuda_available()) {
    throw std::runtime_error(std::string("CUDA backend unavailable: ") +
                             cuda_unavailable_reason());
  }
  return make_cuda_backend(p);
#else
  throw std::runtime_error(std::string("CUDA backend not compiled: ") +
                           cuda_unavailable_reason());
#endif
}

bool cuda_compiled() {
#ifdef AXION_CUDA
  return true;
#else
  return false;
#endif
}

}  // namespace axion
