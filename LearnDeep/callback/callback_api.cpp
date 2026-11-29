// Public callback API implementation. Built in the callback library so users
// of <api/tensor.h> never need the internal callback headers.

#include <api/tensor.h>

#include <callback/callback.hpp>
#include <callback/callback_manager.hpp>

#include <utility>

namespace {

CallbackTrace *trace_impl(const tf::callback::trace &trace_handle) {
  return static_cast<CallbackTrace *>(trace_handle.operator->());
}

} // namespace

bool tf::callback::registerBehavior(std::string_view name,
                                    behavior_factory factory) {
  return CallbackManager::instance().registerCallback(name,
                                                      std::move(factory));
}

tf::callback::callback::callback(std::shared_ptr<behavior> impl, callback_id id)
    : callback_ptr_(std::move(impl)), id_(id) {}

tf::callback::callback::callback(std::string_view type_name)
    : callback(type_name, config{}) {}

tf::callback::callback::callback(std::string_view type_name,
                                 const config &cfg) {
  this->id_ = CallbackManager::instance().create(type_name, cfg);
  if (this->id_ != invalid_callback_id)
    this->callback_ptr_ = CallbackManager::instance().getCallback(this->id_);
}

tf::callback::callback tf::callback::callback::from_id(callback_id id) {
  std::shared_ptr<behavior> impl = CallbackManager::instance().getCallback(id);
  return impl ? callback(std::move(impl), id) : callback();
}

bool tf::callback::callback::call_on_training_begin(tf::model &model) const {
  return this->callback_ptr_ ? this->callback_ptr_->callOnTrainingBegin(model)
                             : true;
}

void tf::callback::callback::call_on_training_end() const {
  if (this->callback_ptr_)
    this->callback_ptr_->callOnTrainingEnd();
}

void tf::callback::callback::call_on_epoch_begin() const {
  if (this->callback_ptr_)
    this->callback_ptr_->callOnEpochBegin();
}

void tf::callback::callback::call_on_epoch_end() const {
  if (this->callback_ptr_)
    this->callback_ptr_->callOnEpochEnd();
}

void tf::callback::callback::call_on_batch_begin(unsigned const epoch_no) const {
  if (this->callback_ptr_)
    this->callback_ptr_->callOnBatchBegin(epoch_no);
}

void tf::callback::callback::call_on_batch_end(unsigned const epoch_no) const {
  if (this->callback_ptr_)
    this->callback_ptr_->callOnBatchEnd(epoch_no);
}

bool tf::callback::callback::stop_epoch() const {
  return this->callback_ptr_ ? this->callback_ptr_->stopEpoch() : false;
}

// --- trace ---

tf::callback::trace::trace() : tf::callback::callback(type::trace, config{}) {}

tf::callback::trace::~trace() = default;

void tf::callback::trace::record_parameter_on_epoch_begin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print_flag) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->onEpochBeginGetTrainableParameter(layer_handle, trainable_parameter,
                                            print_flag);
}

void tf::callback::trace::record_parameter_on_epoch_end(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print_flag) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->onEpochEndGetTrainableParameter(layer_handle, trainable_parameter,
                                          print_flag);
}

void tf::callback::trace::record_parameter_on_batch_begin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print_flag) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->recordTrainableParameterOnBatchBegin(layer_handle, trainable_parameter,
                                               print_flag);
}

void tf::callback::trace::record_parameter_on_batch_end(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print_flag) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->recordTrainableParameterOnBatchEnd(layer_handle, trainable_parameter,
                                             print_flag);
}

void tf::callback::trace::record_scalar_loss_on_epoch_end(
    tf::loss::loss loss) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->recordScalerLossEpochEnd(loss.id());
}

void tf::callback::trace::record_tensor_loss_on_epoch_end(
    tf::loss::loss loss, std::string_view loss_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->recordTensorLossEpochEnd(loss.id(), loss_parameter);
}

void tf::callback::trace::record_scalar_loss_on_batch_end(tf::loss::loss loss) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->recordScalerLossBatchEnd(loss.id());
}

void tf::callback::trace::record_tensor_loss_on_batch_end(
    tf::loss::loss loss, std::string_view loss_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    impl->recordTensorLossBatchEnd(loss.id(), loss_parameter);
}

std::vector<std::vector<tf::tensor>>
tf::callback::trace::get_parameter_on_epoch_begin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getTrainableParameterEpochOnBegin(layer_handle,
                                                   trainable_parameter);
  return {};
}

std::vector<std::vector<tf::tensor>>
tf::callback::trace::get_parameter_on_epoch_end(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getTrainableParameterEpochOnEnd(layer_handle,
                                                  trainable_parameter);
  return {};
}

std::vector<std::vector<std::vector<tf::tensor>>>
tf::callback::trace::get_parameter_on_batch_begin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getTrainableParameterBatchOnBegin(layer_handle,
                                                    trainable_parameter);
  return {};
}

std::vector<std::vector<std::vector<tf::tensor>>>
tf::callback::trace::get_parameter_on_batch_end(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getTrainableParameterBatchOnEnd(layer_handle,
                                                  trainable_parameter);
  return {};
}

std::vector<std::float64_t>
tf::callback::trace::get_scaler_loss_on_epoch_end(tf::loss::loss loss) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getScalerLossEpochEnd(loss.id());
  return {};
}

std::vector<std::vector<tf::tensor>>
tf::callback::trace::get_tensor_loss_on_epoch_end(
    tf::loss::loss loss, std::string_view loss_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getLossParameterEpochEnd(loss.id(), loss_parameter);
  return {};
}

std::vector<std::vector<std::float64_t>>
tf::callback::trace::get_scaler_loss_on_batch_end(tf::loss::loss loss) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getScalerLossBatchEnd(loss.id());
  return {};
}

std::vector<std::vector<std::vector<tf::tensor>>>
tf::callback::trace::get_tensor_loss_on_batch_end(
    tf::loss::loss loss, std::string_view loss_parameter) {
  if (CallbackTrace *impl = trace_impl(*this))
    return impl->getLossParameterBatchEnd(loss.id(), loss_parameter);
  return {};
}

tf::callback::callback tf::callback::trace::callback() const { return *this; }

// --- earlystopping ---

tf::callback::earlystopping::earlystopping(tf::loss::loss loss, int patience,
                                           float min_delta, bool minimize) {
  config cfg;
  cfg.set(std::string(parameter::loss_id), loss.id());
  cfg.set(std::string(parameter::patience), static_cast<double>(patience));
  cfg.set(std::string(parameter::min_delta), static_cast<double>(min_delta));
  cfg.set(std::string(parameter::minimize), minimize);

  this->id_ = CallbackManager::instance().create(type::earlystopping, cfg);
  if (this->id_ != invalid_callback_id)
    this->callback_ptr_ = CallbackManager::instance().getCallback(this->id_);
}

tf::callback::callback tf::callback::earlystopping::callback() const {
  return *this;
}
