// Library Headers
#include "callback.hpp"
#include <absl/log/log.h>
#include <limits>

namespace {

template <typename T>
T config_value(const tf::callback::config &config, std::string_view key,
               T fallback) {
  const T *value = config.getAs<T>(std::string(key));
  return value ? *value : fallback;
}

} // namespace

REGISTER_CALLBACK(
    tf::callback::type::earlystopping,
    [](const tf::callback::config &config)
        -> std::unique_ptr<tf::callback::behavior> {
      const std::uint64_t *id =
          config.getAs<std::uint64_t>(std::string(tf::callback::parameter::loss_id));
      if (!id || *id == tf::loss::invalid_loss_id)
        return nullptr;

      const int patience = static_cast<int>(config_value<double>(
          config, tf::callback::parameter::patience, 0.0));
      const float min_delta = static_cast<float>(config_value<double>(
          config, tf::callback::parameter::min_delta, 0.0));
      const bool minimize =
          config_value<bool>(config, tf::callback::parameter::minimize, true);

      return std::make_unique<CallbackEarlyStopping>(
          static_cast<tf::loss::loss_id>(*id), patience, min_delta, minimize);
    });

CallbackEarlyStopping::CallbackEarlyStopping(tf::loss::loss_id id, int patience,
                                             float min_delta, bool minimize)
    : loss_id(id), patience(patience), min_delta(min_delta),
      minimize(minimize), early_stopping(false),
      num_epochs_holding_min_delta(0),
      best_loss(minimize ? std::numeric_limits<std::float64_t>::max()
                         : std::numeric_limits<std::float64_t>::lowest()) {}

CallbackEarlyStopping::CallbackEarlyStopping(tf::loss::loss loss, int patience,
                                             float min_delta, bool minimize)
    : CallbackEarlyStopping(loss.id(), patience, min_delta, minimize) {}

void CallbackEarlyStopping::callOnEpochEnd() {
  // Loss access goes through the public tensor API handle; the callback
  // module has no dependency on LossRegistry.
  const tf::loss::loss loss = tf::loss::loss::from_id(this->loss_id);
  if (!loss)
    return;

  const std::float64_t current_loss = loss.get_epoch_end_loss();
  this->scalar_loss.push_back(current_loss);

  if (this->scalar_loss.size() == 1) {
    this->best_loss = current_loss;
    return;
  }

  if (this->minimize) {
    if (current_loss < this->best_loss - this->min_delta) {
      this->best_loss = current_loss;
      this->num_epochs_holding_min_delta = 0;
    } else {
      this->num_epochs_holding_min_delta++;
    }
  } else {
    if (current_loss > this->best_loss + this->min_delta) {
      this->best_loss = current_loss;
      this->num_epochs_holding_min_delta = 0;
    } else {
      this->num_epochs_holding_min_delta++;
    }
  }
}

bool CallbackEarlyStopping::stopEpoch() {
  return this->patience > 0 &&
         this->num_epochs_holding_min_delta >=
             static_cast<unsigned>(this->patience);
}
