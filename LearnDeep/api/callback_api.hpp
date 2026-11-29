#ifndef LD_CALLBACK_API_H
#define LD_CALLBACK_API_H

// Public callback API. tensor.h includes this header, so users normally only
// need <api/tensor.h>. Including this header directly also works because it
// pulls in tensor.h before declaring the callback types.

#include <api/tensor.h>

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace tf {
namespace callback {

using callback_id = std::uint64_t;
inline constexpr callback_id invalid_callback_id = 0;

namespace type {
inline constexpr std::string_view trace{"callback_trace"};
inline constexpr std::string_view earlystopping{"callback_earlystopping"};
inline constexpr std::string_view early_stopping{earlystopping};
} // namespace type

namespace parameter {
inline constexpr std::string_view loss_id{"loss_id"};
inline constexpr std::string_view patience{"patience"};
inline constexpr std::string_view min_delta{"min_delta"};
inline constexpr std::string_view minimize{"minimize"};
} // namespace parameter

using CallbackParameterValue = std::variant<std::uint64_t, unsigned, double,
                                            bool, std::string, tf::tensor>;

// Training-time inputs cross the API boundary as stable ids. Passing this
// context instead of tf::model keeps the callback API independent of Model.
struct context {
  // Plain ids avoid a header cycle with <api/layer_api.h>; layer_id is the
  // same std::uint64_t alias, so callers can pass their vectors unchanged.
  std::vector<std::uint64_t> layers;
  std::vector<tf::loss::loss_id> losses;
};

// Public configuration for callbacks created through the registry.
struct config {
  std::unordered_map<std::string, CallbackParameterValue> values;

  bool empty() const { return values.empty(); }

  bool has(const std::string &key) const { return values.count(key) != 0; }

  const CallbackParameterValue *get(const std::string &key) const {
    auto it = values.find(key);
    return it == values.end() ? nullptr : &it->second;
  }

  CallbackParameterValue *get(const std::string &key) {
    auto it = values.find(key);
    return it == values.end() ? nullptr : &it->second;
  }

  void set(std::string key, CallbackParameterValue value) {
    values.insert_or_assign(std::move(key), std::move(value));
  }

  template <typename T> const T *getAs(const std::string &key) const {
    const CallbackParameterValue *value = get(key);
    return value ? std::get_if<T>(value) : nullptr;
  }

  config &with(std::string key, CallbackParameterValue value) {
    set(std::move(key), std::move(value));
    return *this;
  }
};

// Public contract implemented by built-in and out-of-tree callbacks. It has no
// framework-internal dependencies; id lookup happens through public handles.
class behavior {
public:
  virtual ~behavior() = default;

  virtual bool callOnTrainingBegin(const context &ctx) {
    (void)ctx;
    return true;
  }

  virtual void callOnEpochBegin() {}
  virtual void callOnBatchBegin(unsigned const epoch_no) { (void)epoch_no; }
  virtual void callOnBatchEnd(unsigned const epoch_no) { (void)epoch_no; }
  virtual void callOnEpochEnd() {}
  virtual void callOnTrainingEnd() {}
  virtual bool stopEpoch() { return false; }
};

// A factory returns raw ownership to CallbackManager, which is the only place
// that stores a polymorphic callback pointer.
using behavior_factory = std::function<behavior *(const config &)>;

template <typename T, typename... Args>
behavior *make_behavior(Args &&...args) {
  return new T(std::forward<Args>(args)...);
}

bool registerBehavior(std::string_view name, behavior_factory factory);

// A stable id is the entire public handle state. CallbackManager owns the
// behavior and dispatches every hook; invalid ids are safe no-ops.
class callback {
protected:
  callback_id id_{invalid_callback_id};

public:
  callback() = default;
  callback(std::nullptr_t) noexcept {}
  callback(std::string_view type_name);
  callback(std::string_view type_name, const config &cfg);
  virtual ~callback() = default;

  // Resolve a live callback from its stable public id.
  static callback from_id(callback_id id);

  callback_id id() const noexcept { return id_; }
  bool valid() const noexcept;
  explicit operator bool() const noexcept { return valid(); }

  bool call_on_training_begin(const context &ctx) const;
  // Convenience overload defined in tensor.cpp, where tf::model is complete.
  bool call_on_training_begin(const tf::model &model) const;
  void call_on_training_end() const;
  void call_on_epoch_begin() const;
  void call_on_epoch_end() const;
  void call_on_batch_begin(unsigned const epoch_no) const;
  void call_on_batch_end(unsigned const epoch_no) const;
  bool stop_epoch() const;
};

struct trace : public callback {
  trace();
  ~trace() override;

  void record_parameter_on_epoch_begin(const tf::layer::layer &layer_handle,
                                       const std::string &trainable_parameter,
                                       bool print_flag = false);
  void record_parameter_on_epoch_end(const tf::layer::layer &layer_handle,
                                     const std::string &trainable_parameter,
                                     bool print_flag = false);
  void record_parameter_on_batch_begin(const tf::layer::layer &layer_handle,
                                       const std::string &trainable_parameter,
                                       bool print_flag = false);
  void record_parameter_on_batch_end(const tf::layer::layer &layer_handle,
                                     const std::string &trainable_parameter,
                                     bool print_flag = false);

  void record_scalar_loss_on_epoch_end(tf::loss::loss loss);
  void record_tensor_loss_on_epoch_end(tf::loss::loss loss,
                                       std::string_view loss_parameter);
  void record_scalar_loss_on_batch_end(tf::loss::loss loss);
  void record_tensor_loss_on_batch_end(tf::loss::loss loss,
                                       std::string_view loss_parameter);

  std::vector<std::vector<tf::tensor>>
  get_parameter_on_epoch_begin(const tf::layer::layer &layer_handle,
                               const std::string &trainable_parameter);
  std::vector<std::vector<tf::tensor>>
  get_parameter_on_epoch_end(const tf::layer::layer &layer_handle,
                             const std::string &trainable_parameter);
  std::vector<std::vector<std::vector<tf::tensor>>>
  get_parameter_on_batch_begin(const tf::layer::layer &layer_handle,
                               const std::string &trainable_parameter);
  std::vector<std::vector<std::vector<tf::tensor>>>
  get_parameter_on_batch_end(const tf::layer::layer &layer_handle,
                             const std::string &trainable_parameter);

  std::vector<std::float64_t>
  get_scaler_loss_on_epoch_end(tf::loss::loss loss);
  std::vector<std::vector<tf::tensor>>
  get_tensor_loss_on_epoch_end(tf::loss::loss loss,
                               std::string_view loss_parameter);
  std::vector<std::vector<std::float64_t>>
  get_scaler_loss_on_batch_end(tf::loss::loss loss);
  std::vector<std::vector<std::vector<tf::tensor>>>
  get_tensor_loss_on_batch_end(tf::loss::loss loss,
                               std::string_view loss_parameter);

  // Returns this handle (not an internal Callback pointer).
  callback callback() const;
};

struct earlystopping : public callback {
  earlystopping(tf::loss::loss loss, int patience, float min_delta,
                bool minimize);
  ~earlystopping() override = default;

  callback callback() const;
};

} // namespace callback

// Public self-registration macro for out-of-tree callbacks.
#define LD_CALLBACK_REGISTRATION_CONCAT_INNER(a, b) a##b
#define LD_CALLBACK_REGISTRATION_CONCAT(a, b)                                  \
  LD_CALLBACK_REGISTRATION_CONCAT_INNER(a, b)

#define REGISTER_CALLBACK(name, ...)                                           \
  namespace {                                                                  \
  [[maybe_unused]] const bool                                                  \
      LD_CALLBACK_REGISTRATION_CONCAT(ld_callback_registration_, __LINE__) =   \
          [] {                                                                 \
            const std::string callback_name{name};                             \
            if (!tf::callback::registerBehavior(callback_name, __VA_ARGS__))   \
              throw std::runtime_error("Failed to register callback: " +       \
                                       callback_name);                        \
            return true;                                                       \
          }();                                                                 \
  } // namespace

} // namespace tf

#endif // LD_CALLBACK_API_H
