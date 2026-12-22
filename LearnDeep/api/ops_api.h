#ifndef LD_OPS_API_H
#define LD_OPS_API_H

// C++ Headers
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

// Library Headers
#include <api/tensor.h>

template <typename T> class Tensor;
class Graph;


namespace tf {
namespace ops {

namespace type {
inline constexpr std::string_view add("add");
inline constexpr std::string_view mul("mul");
inline constexpr std::string_view sub("sub");
inline constexpr std::string_view div("div");
inline constexpr std::string_view matmul("matmul");
inline constexpr std::string_view greater_than_zero("greater_than_zero");
inline constexpr std::string_view relu("relu");
inline constexpr std::string_view sigmoid("sigmoid");
inline constexpr std::string_view sqrt("sqrt");
inline constexpr std::string_view transpose("transpose");
inline constexpr std::string_view pow("pow");
inline constexpr std::string_view scale("scale");
inline constexpr std::string_view softmax("softmax");
inline constexpr std::string_view mean("mean");
inline constexpr std::string_view reducesum("reducesum");
inline constexpr std::string_view log("log");
} // namespace type

namespace parameter {
inline constexpr std::string_view keep_dims{"keep_dims"};
inline constexpr std::string_view exponent{"exponent"};
inline constexpr std::string_view scale{"scale"};
inline constexpr std::string_view axis{"axis"};
inline constexpr std::string_view reduction_dims{"reduction_dims"};
} // namespace parameter

using OpsParameterValue =
    std::variant<std::uint64_t, unsigned, double, bool, std::string,
                 std::vector<unsigned>>;

struct config {
  std::unordered_map<std::string, OpsParameterValue> values;

  bool empty() const { return values.empty(); }

  bool has(const std::string &key) const { return values.count(key) != 0; }

  const OpsParameterValue *get(const std::string &key) const {
    auto it = values.find(key);
    return it == values.end() ? nullptr : &it->second;
  }

  OpsParameterValue *get(const std::string &key) {
    auto it = values.find(key);
    return it == values.end() ? nullptr : &it->second;
  }

  void set(std::string key, OpsParameterValue value) {
    values.insert_or_assign(std::move(key), std::move(value));
  }

  template <typename T> const T *getAs(const std::string &key) const {
    const OpsParameterValue *value = get(key);
    return value ? std::get_if<T>(value) : nullptr;
  }

  template <typename T> T *getAs(const std::string &key) {
    OpsParameterValue *value = get(key);
    return value ? std::get_if<T>(value) : nullptr;
  }

  config &with(std::string key, OpsParameterValue value) {
    set(std::move(key), std::move(value));
    return *this;
  }
};

// Dtype capability metadata for an operation (KAN-44 phase 8). Dtype identity
// is a stable string name so custom dtypes can appear in contracts without
// depending on the compact built-in enum. A dtype being registrable for storage
// or forward kernels does not imply that backward kernels exist for it.
struct dtype_contract {
  std::string_view operation;
  std::vector<std::string_view> supported_dtypes;
  std::vector<std::string_view> gradient_dtypes;

  bool supports_dtype(std::string_view dtype) const;
  bool supports_gradient_dtype(std::string_view dtype) const;
};

// Public contract implemented by built-in and out-of-tree ops. It mirrors the
// callback pattern (name + factory registration), while keeping the graph-facing
// execution/gradient methods used by the runtime.
class behavior {
protected:
  bool warning_handled = false;
  config config_;

public:
  virtual ~behavior() = default;

  // Operation identity for dtype-capability lookup. Defaults to empty for
  // legacy/out-of-tree ops, which conservatively declare float64-only support.
  virtual std::string_view operation_name() const { return {}; }
  virtual dtype_contract dtype_constraints() const;

  // Stores semantic parameters on the behavior. The manager calls this before
  // configure(); manual/internal call sites that build ops directly must do the
  // same before reading params.
  void setConfig(const config &cfg) { config_ = cfg; }
  const config &getConfig() const { return config_; }

  template <typename T> const T *param(std::string_view key) const {
    return config_.getAs<T>(std::string(key));
  }

  template <typename T> T param_or(std::string_view key, T fallback) const {
    const T *value = param<T>(key);
    if (value)
      return *value;

    // Accept the common integer literal forms used by config callers.
    if constexpr (std::is_same_v<T, unsigned>) {
      if (const auto *v = param<std::uint64_t>(key))
        return static_cast<unsigned>(*v);
    } else if constexpr (std::is_same_v<T, std::uint64_t>) {
      if (const auto *v = param<unsigned>(key))
        return static_cast<std::uint64_t>(*v);
    } else if constexpr (std::is_same_v<T, double>) {
      if (const auto *v = param<unsigned>(key))
        return static_cast<double>(*v);
      if (const auto *v = param<std::uint64_t>(key))
        return static_cast<double>(*v);
    }
    return fallback;
  }

  virtual void compute() = 0;
  virtual void initializeoutput(Tensor<std::float64_t> *) = 0;
  virtual void initializeinputs(Tensor<std::float64_t> **input_a) = 0;

  virtual Tensor<std::float64_t> *getoutput() = 0;
  virtual std::vector<Tensor<std::float64_t> *> getinputs() = 0;

  // Validation/normalization hook. Config is already stored in config_ by
  // setConfig(); overrides should read/update config_ rather than copy fields.
  // Default stores config for compatibility with direct configure(cfg) calls.
  virtual void configure(const config &cfg) { setConfig(cfg); }

  virtual void addGradGraph(Graph * /*gradient_graph*/) {}
  virtual Tensor<std::float64_t> *
  getOutgoingGradientTensor(Tensor<std::float64_t> * /*gradient_input*/) {
    return nullptr;
  }
  virtual Tensor<std::float64_t> *
  getIncomingGradientTensor(Tensor<std::float64_t> * /*tensor*/) {
    return nullptr;
  }
  virtual std::vector<Tensor<std::float64_t> *> getAllOutgoingGradientTensors() {
    return {};
  }

  virtual void printinputs() {}
  virtual void printoutput() {}
  virtual void autograd() {}
  virtual void destory() {}

  // Legacy hooks still declared on some ops implementations.
  virtual void recursive_iterator(unsigned /*index*/, unsigned * /*dimension_arr*/,
                                  Tensor<std::float64_t> /*input_b*/,
                                  Tensor<std::float64_t> & /*output*/,
                                  std::string /*function_name*/,
                                  unsigned * /*ui_arr*/,
                                  std::float64_t * /*dl_arr*/,
                                  Tensor<std::float64_t> * /*misc_arr*/) {}
  virtual void recursive_sum(unsigned /*index*/, unsigned * /*dimension_arr*/,
                             Tensor<std::float64_t> /*input_b*/,
                             Tensor<std::float64_t> & /*output*/,
                             unsigned /*reduction_dim*/,
                             std::float64_t * /*temp_input*/) {}
};

// A factory returns raw ownership to the graph/runtime, which is the only place
// that stores a polymorphic ops pointer.
using behavior_factory = std::function<behavior *(const config &)>;

template <typename T, typename... Args>
behavior *make_behavior(Args &&...args) {
  return new T(std::forward<Args>(args)...);
}

bool registerBehavior(std::string_view name, behavior_factory factory);

// Public tensor-level ops API (keeps existing call sites working).
tf::tensor add(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor sub(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor mul(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor div(const tf::tensor &a, const tf::tensor &b,
               bool graph_flag = true);
tf::tensor matmul(const tf::tensor &a, const tf::tensor &b,
                  bool graph_flag = true);

tf::tensor greater_than_zero(const tf::tensor &input, bool graph_flag = true);
tf::tensor log(const tf::tensor &input, bool graph_flag = true);
tf::tensor relu(const tf::tensor &input, bool graph_flag = true);
tf::tensor sigmoid(const tf::tensor &input, bool graph_flag = true);
tf::tensor sqrt(const tf::tensor &input, bool graph_flag = true);
tf::tensor transpose(const tf::tensor &input, bool graph_flag = true);

tf::tensor pow(const tf::tensor &input, unsigned exponent,
               bool graph_flag = true);
tf::tensor scale(const tf::tensor &input, std::float64_t scaleFactor,
                 bool graph_flag = true);
tf::tensor softmax(const tf::tensor &input, unsigned axis = 0,
                   bool graph_flag = true);

tf::tensor mean(const tf::tensor &input, unsigned dim, bool graph_flag = true);
tf::tensor reducesum(const tf::tensor &input, std::vector<unsigned> axis,
                     bool keep_dims = false, bool graph_flag = true);

} // namespace ops
} // namespace tf

// Public self-registration macro for out-of-tree ops.
#define LD_OPS_REGISTRATION_CONCAT_INNER(a, b) a##b
#define LD_OPS_REGISTRATION_CONCAT(a, b) LD_OPS_REGISTRATION_CONCAT_INNER(a, b)

#define REGISTER_OPS(name, ...)                                                \
  namespace {                                                                  \
  [[maybe_unused]] const bool LD_OPS_REGISTRATION_CONCAT(ld_ops_registration_, \
                                                         __LINE__) = [] {      \
    const std::string ops_name{name};                                          \
    if (!tf::ops::registerBehavior(ops_name, __VA_ARGS__))                     \
      throw std::runtime_error("Failed to register ops: " + ops_name);         \
    return true;                                                               \
  }();                                                                         \
  } // namespace

#endif // LD_OPS_API_H
