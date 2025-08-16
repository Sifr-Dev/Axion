#include "axion/backend.h"

namespace axion {

bool cuda_available() { return false; }

const char* cuda_unavailable_reason() {
  return "binary built without AXION_CUDA (configure with -DAXION_CUDA=ON and nvcc)";
}

}  // namespace axion
