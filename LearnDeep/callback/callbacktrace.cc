// C++ Headers
#include <algorithm>
#include <ranges>
#include <utility>

// Library Headers
#include "callback.hpp"
#include <absl/log/log.h>
#include <vector>

REGISTER_CALLBACK(
    tf::callback::type::trace,
    [](const tf::callback::config &) -> std::unique_ptr<tf::callback::behavior> {
      return std::make_unique<CallbackTrace>();
    });

namespace {

using LayerRegistrationMap =
    std::unordered_map<tf::layer::layer_id,
                       std::vector<std::pair<std::string, bool>>>;

void eraseDeadLayerIds(LayerRegistrationMap &registrations) {
  for (auto it = registrations.begin(); it != registrations.end();) {
    if (!tf::layer::layer::from_id(it->first).valid())
      it = registrations.erase(it);
    else
      ++it;
  }
}

template <typename Map> void eraseDeadLossMapIds(Map &registrations) {
  for (auto it = registrations.begin(); it != registrations.end();) {
    if (!tf::loss::loss::from_id(it->first).valid())
      it = registrations.erase(it);
    else
      ++it;
  }
}

template <typename Set> void eraseDeadLossSetIds(Set &ids) {
  for (auto it = ids.begin(); it != ids.end();) {
    if (!tf::loss::loss::from_id(*it).valid())
      it = ids.erase(it);
    else
      ++it;
  }
}

// Make an owning copy of a graph tensor. Callback history must outlive the
// layer/loss that produced it, so storing non-owning aliases is not enough.
tf::tensor snapshot_tensor(const tf::tensor &source) {
  std::vector<unsigned> dims;
  for (unsigned i = 0; i < source.getNoOfDimensions(); i++)
    dims.push_back(source.getDimensions()[i]);

  tf::tensor snapshot;
  snapshot.tf_create(dims, source.dt_type);
  snapshot.tensor_of(source.getData());
  return snapshot;
}

std::vector<tf::tensor> snapshot_tensors(const std::vector<tf::tensor> &sources) {
  std::vector<tf::tensor> snapshots;
  snapshots.reserve(sources.size());
  for (const tf::tensor &source : sources)
    snapshots.push_back(snapshot_tensor(source));
  return snapshots;
}

} // namespace

CallbackTrace::CallbackTrace(unsigned callback_level) {
  this->callback_level = callback_level;
}

CallbackTrace::~CallbackTrace() = default;

void CallbackTrace::onEpochBeginGetTrainableParameter(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print) {
  const tf::layer::layer_id id = layer_handle.id();
  if (layer_handle.valid() && tf::layer::layer::from_id(id).valid())
    this->layers_on_epoch_begin[id].push_back({trainable_parameter, print});
}

void CallbackTrace::onEpochEndGetTrainableParameter(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print) {
  const tf::layer::layer_id id = layer_handle.id();
  if (layer_handle.valid() && tf::layer::layer::from_id(id).valid())
    this->layers_on_epoch_end[id].push_back({trainable_parameter, print});
}

void CallbackTrace::recordTrainableParameterOnBatchBegin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print) {
  const tf::layer::layer_id id = layer_handle.id();
  if (layer_handle.valid() && tf::layer::layer::from_id(id).valid())
    this->layers_on_batch_begin[id].push_back({trainable_parameter, print});
}

void CallbackTrace::recordTrainableParameterOnBatchEnd(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter, bool print) {
  const tf::layer::layer_id id = layer_handle.id();
  if (layer_handle.valid() && tf::layer::layer::from_id(id).valid())
    this->layers_on_batch_end[id].push_back({trainable_parameter, print});
}

void CallbackTrace::recordScalerLossEpochEnd(tf::loss::loss_id id) {
  this->losses_on_epoch_end.insert(id);
}

void CallbackTrace::recordTensorLossEpochEnd(tf::loss::loss_id id,
                                             std::string_view loss_parameter) {
  this->loss_parameters_on_epoch_end[id].emplace_back(loss_parameter);
}

void CallbackTrace::recordScalerLossBatchEnd(tf::loss::loss_id id) {
  this->losses_on_batch_end.insert(id);
}

void CallbackTrace::recordTensorLossBatchEnd(tf::loss::loss_id id,
                                             std::string_view loss_parameter) {
  this->loss_parameters_on_batch_end[id].emplace_back(loss_parameter);
}

std::vector<std::vector<tf::tensor>>
CallbackTrace::getTrainableParameterEpochOnBegin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {

  const tf::layer::layer_id id = layer_handle.id();
  auto layer = this->layer_parameter_on_epoch_begin.find(id);
  if (layer == this->layer_parameter_on_epoch_begin.end()) {
    LOG(ERROR) << "Sever! Layer was not registered for callback.\n";
    return {};
  }

  auto parameter = layer->second.find(trainable_parameter);
  if (parameter == layer->second.end()) {
    LOG(ERROR) << "Sever! this parameter was not registered for callback.\n";
    return {};
  }
  return parameter->second;
}

std::vector<std::vector<tf::tensor>>
CallbackTrace::getTrainableParameterEpochOnEnd(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {

  const tf::layer::layer_id id = layer_handle.id();
  auto layer = this->layer_parameter_on_epoch_end.find(id);
  if (layer == this->layer_parameter_on_epoch_end.end()) {
    LOG(ERROR) << "Sever! Layer was not registered for callback.\n";
    return {};
  }

  auto parameter = layer->second.find(trainable_parameter);
  if (parameter == layer->second.end()) {
    LOG(ERROR) << "Sever! this parameter was not registered for callback.\n";
    return {};
  }
  return parameter->second;
}

std::vector<std::vector<std::vector<tf::tensor>>>
CallbackTrace::getTrainableParameterBatchOnBegin(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {

  const tf::layer::layer_id id = layer_handle.id();
  auto layer = this->layer_parameter_on_batch_begin.find(id);
  if (layer == this->layer_parameter_on_batch_begin.end()) {
    LOG(ERROR) << "Sever! Layer was not registered for callback.\n";
    return {};
  }

  auto parameter = layer->second.find(trainable_parameter);
  if (parameter == layer->second.end()) {
    LOG(ERROR) << "Sever! this parameter was not registered for callback.\n";
    return {};
  }
  return parameter->second;
}

std::vector<std::vector<std::vector<tf::tensor>>>
CallbackTrace::getTrainableParameterBatchOnEnd(
    const tf::layer::layer &layer_handle,
    const std::string &trainable_parameter) {

  const tf::layer::layer_id id = layer_handle.id();
  auto layer = this->layer_parameter_on_batch_end.find(id);
  if (layer == this->layer_parameter_on_batch_end.end()) {
    LOG(ERROR) << "Sever! Layer was not registered for callback.\n";
    return {};
  }

  auto parameter = layer->second.find(trainable_parameter);
  if (parameter == layer->second.end()) {
    LOG(ERROR) << "Sever! this parameter was not registered for callback.\n";
    return {};
  }
  return parameter->second;
}

std::vector<std::float64_t>
CallbackTrace::getScalerLossEpochEnd(tf::loss::loss_id id) {
  return this->scalar_loss_epoch_end[id];
}

std::vector<std::vector<tf::tensor>>
CallbackTrace::getLossParameterEpochEnd(tf::loss::loss_id id,
                                        std::string_view loss_parameter) {
  return this->tensor_loss_epoch_end[id][std::string(loss_parameter)];
}

std::vector<std::vector<std::float64_t>>
CallbackTrace::getScalerLossBatchEnd(tf::loss::loss_id id) {
  return this->scalar_loss_batch_end[id];
}

std::vector<std::vector<std::vector<tf::tensor>>>
CallbackTrace::getLossParameterBatchEnd(tf::loss::loss_id id,
                                        std::string_view loss_parameter) {
  return this->tensor_loss_batch_end[id][std::string(loss_parameter)];
}

void CallbackTrace::callOnEpochBegin() {
  if (this->print_callback_log)
    std::cout << "Callback before Epoch Begin: \n";
  std::vector<tf::layer::layer_id> layer_ids(
      std::views::keys(layers_on_epoch_begin).begin(),
      std::views::keys(layers_on_epoch_begin).end());
  for (tf::layer::layer_id id : layer_ids) {
    const tf::layer::layer layer = tf::layer::layer::from_id(id);
    if (!layer)
      continue;

    for (auto [layer_parameter, flag] : layers_on_epoch_begin[id]) {
      std::vector<tf::tensor> epoch_begin_tensors =
          snapshot_tensors(layer.getParameter(layer_parameter, flag));
      layer_parameter_on_epoch_begin[id][layer_parameter].push_back(
          std::move(epoch_begin_tensors));
    }
  }
}

void CallbackTrace::callOnEpochEnd() {
  /* --- layer parameters */
  if (this->print_callback_log)
    std::cout << "Callback after Epoch End: \n";
  std::vector<tf::layer::layer_id> layer_ids(
      std::views::keys(layers_on_epoch_end).begin(),
      std::views::keys(layers_on_epoch_end).end());

  for (tf::layer::layer_id id : layer_ids) {
    const tf::layer::layer layer = tf::layer::layer::from_id(id);
    if (!layer)
      continue;

    for (auto [layer_parameter, flag] : layers_on_epoch_end[id]) {
      std::vector<tf::tensor> epoch_end_tensors =
          snapshot_tensors(layer.getParameter(layer_parameter, flag));
      this->layer_parameter_on_epoch_end[id][layer_parameter].push_back(
          std::move(epoch_end_tensors));
    }
  }

  /* --- scalar loss --- */
  for (tf::loss::loss_id id : this->losses_on_epoch_end) {
    const tf::loss::loss loss = tf::loss::loss::from_id(id);
    if (!loss)
      continue;
    this->scalar_loss_epoch_end[id].push_back(loss.get_epoch_end_loss());
  }

  /* --- tensor loss --- */
  for (auto &[id, loss_parameters] : this->loss_parameters_on_epoch_end) {
    const tf::loss::loss loss = tf::loss::loss::from_id(id);
    if (!loss)
      continue;

    for (const std::string &loss_parameter : loss_parameters) {
      std::vector<tf::tensor> tensors =
          snapshot_tensors(loss.getParameter(loss_parameter));
      this->tensor_loss_epoch_end[id][loss_parameter].push_back(
          std::move(tensors));
    }
  }
}

void CallbackTrace::callOnBatchBegin(unsigned const epoch_no) {
  if (this->print_callback_log)
    std::cout << "Callback before Epoch Begin: \n";
  std::vector<tf::layer::layer_id> layer_ids(
      std::views::keys(layers_on_batch_begin).begin(),
      std::views::keys(layers_on_batch_begin).end());
  for (tf::layer::layer_id id : layer_ids) {
    const tf::layer::layer layer = tf::layer::layer::from_id(id);
    if (!layer)
      continue;

    for (auto [layer_parameter, flag] : layers_on_batch_begin[id]) {
      std::vector<tf::tensor> batch_begin_tensors =
          snapshot_tensors(layer.getParameter(layer_parameter, flag));

      if (layer_parameter_on_batch_begin[id][layer_parameter].size() ==
          epoch_no)
        layer_parameter_on_batch_begin[id][layer_parameter].resize(epoch_no +
                                                                   1);

      layer_parameter_on_batch_begin[id][layer_parameter][epoch_no].push_back(
          std::move(batch_begin_tensors));
    }
  }
}

void CallbackTrace::callOnBatchEnd(unsigned const epoch_no) {
  /* --- layer parameters */
  if (this->print_callback_log)
    std::cout << "Callback after Epoch End: \n";
  std::vector<tf::layer::layer_id> layer_ids(
      std::views::keys(layers_on_batch_end).begin(),
      std::views::keys(layers_on_batch_end).end());

  for (tf::layer::layer_id id : layer_ids) {
    const tf::layer::layer layer = tf::layer::layer::from_id(id);
    if (!layer)
      continue;

    for (auto [layer_parameter, flag] : layers_on_batch_end[id]) {
      std::vector<tf::tensor> batch_end_tensors =
          snapshot_tensors(layer.getParameter(layer_parameter, flag));

      if (layer_parameter_on_batch_end[id][layer_parameter].size() == epoch_no)
        layer_parameter_on_batch_end[id][layer_parameter].resize(epoch_no + 1);

      layer_parameter_on_batch_end[id][layer_parameter][epoch_no].push_back(
          std::move(batch_end_tensors));
    }
  }

  /* --- scalar loss --- */
  for (tf::loss::loss_id id : this->losses_on_batch_end) {
    const tf::loss::loss loss = tf::loss::loss::from_id(id);
    if (!loss)
      continue;
    if (this->scalar_loss_batch_end[id].size() == epoch_no)
      this->scalar_loss_batch_end[id].resize(epoch_no + 1);
    this->scalar_loss_batch_end[id][epoch_no].push_back(loss.get_loss());
  }

  /* --- tensor loss --- */
  for (auto &[id, loss_parameters] : this->loss_parameters_on_batch_end) {
    const tf::loss::loss loss = tf::loss::loss::from_id(id);
    if (!loss)
      continue;

    for (const std::string &loss_parameter : loss_parameters) {
      std::vector<tf::tensor> tensors =
          snapshot_tensors(loss.getParameter(loss_parameter));
      if (this->tensor_loss_batch_end[id][loss_parameter].size() == epoch_no)
        this->tensor_loss_batch_end[id][loss_parameter].resize(epoch_no + 1);
      this->tensor_loss_batch_end[id][loss_parameter][epoch_no].push_back(
          std::move(tensors));
    }
  }
}

void CallbackTrace::pruneStaleLayerIds() {
  eraseDeadLayerIds(this->layers_on_epoch_begin);
  eraseDeadLayerIds(this->layers_on_epoch_end);
  eraseDeadLayerIds(this->layers_on_batch_begin);
  eraseDeadLayerIds(this->layers_on_batch_end);
}

void CallbackTrace::pruneStaleLossIds() {
  eraseDeadLossSetIds(this->losses_on_epoch_end);
  eraseDeadLossMapIds(this->loss_parameters_on_epoch_end);
  eraseDeadLossSetIds(this->losses_on_batch_end);
  eraseDeadLossMapIds(this->loss_parameters_on_batch_end);
}

bool CallbackTrace::callOnTrainingBegin(tf::model &model) {
  this->pruneStaleLayerIds();
  this->pruneStaleLossIds();
  bool flag = this->verifyLayerCallbackSetup(model.get_layers());
  if (flag) {
    this->layers_verification_epoch_begin = true;
    this->layers_verification_epoch_end = true;
    this->layers_verification_batch_begin = true;
    this->layers_verification_batch_end = true;
    flag = flag && this->verifyLossCallbackSetup(model.get_losses());
    if (flag) {
      this->losses_verification_batch_end = true;
      this->losses_verification_epoch_end = true;
    }
  }
  return flag;
}

void CallbackTrace::callOnTrainingEnd() {
  this->layers_verification_epoch_begin = false;
  this->layers_verification_epoch_end = false;
  this->layers_verification_batch_begin = false;
  this->layers_verification_batch_end = false;

  this->losses_verification_batch_end = false;
  this->losses_verification_epoch_end = false;
}

bool CallbackTrace::verifyLayerCallbackSetup(
    const std::vector<tf::layer::layer_id> &layer_ids) {
  bool flag = true;

  if (flag) {
    for (tf::layer::layer_id id : std::views::keys(layers_on_epoch_begin)) {
      if (std::find(layer_ids.begin(), layer_ids.end(), id) == layer_ids.end()) {
        flag = false;
        std::cerr << "Callback set up for layers epoch begin not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }

  if (flag) {
    for (tf::layer::layer_id id : std::views::keys(layers_on_epoch_end)) {
      if (std::find(layer_ids.begin(), layer_ids.end(), id) == layer_ids.end()) {
        flag = false;
        std::cerr << "Callback set up for layers at epoch end not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }

  if (flag) {
    for (tf::layer::layer_id id : std::views::keys(layers_on_batch_begin)) {
      if (std::find(layer_ids.begin(), layer_ids.end(), id) == layer_ids.end()) {
        flag = false;
        std::cerr << "Callback set up for layers at batch begin not matching "
                     "with the model setup.\n";
        break;
      }
    }
  }

  if (flag) {
    for (tf::layer::layer_id id : std::views::keys(layers_on_batch_end)) {
      if (std::find(layer_ids.begin(), layer_ids.end(), id) == layer_ids.end()) {
        flag = false;
        std::cerr << "Callback set up for layers at batch end not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }
  return flag;
}

bool CallbackTrace::verifyLossCallbackSetup(
    std::vector<tf::loss::loss_id> losses) {
  bool flag = true;

  if (flag) {
    for (tf::loss::loss_id id : this->losses_on_epoch_end) {
      if (std::find(losses.begin(), losses.end(), id) == losses.end()) {
        flag = false;
        std::cerr << "Callback set up for Loss at epoch end not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }

  if (flag) {
    for (tf::loss::loss_id id : this->losses_on_batch_end) {
      if (std::find(losses.begin(), losses.end(), id) == losses.end()) {
        flag = false;
        std::cerr << "Callback set up for Loss at batch end not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }

  if (flag) {
    for (tf::loss::loss_id id :
         std::views::keys(this->loss_parameters_on_epoch_end)) {
      if (std::find(losses.begin(), losses.end(), id) == losses.end()) {
        flag = false;
        std::cerr << "Callback set up for Loss at epoch end not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }

  if (flag) {
    for (tf::loss::loss_id id :
         std::views::keys(this->loss_parameters_on_batch_end)) {
      if (std::find(losses.begin(), losses.end(), id) == losses.end()) {
        flag = false;
        std::cerr << "Callback set up for Loss at batch end not matching with "
                     "the model setup.\n";
        break;
      }
    }
  }
  return flag;
}
