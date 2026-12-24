// C++ Header
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

// Third-party Headers
#include <absl/log/log.h>

// Library Headers
#include "tensor.h"
#include <api/layer_api.h>
#include <losses/loss_registry.hpp>
#include <model/model.hpp>
#include <optimizers/optimizer_registry.hpp>
#include <core/framework/tensor_dtype.hpp>

std::unordered_map<TensorBase *, tf::tensor *> tf::tensor_nodes;
std::unordered_set<TensorBase *> tf::tensor_to_be_spared;

namespace {

std::size_t tensor_release_count = 0;

// Visits the concrete Tensor<T> behind a type-erased TensorBase* using its
// validated runtime descriptor. Built-in dtypes are the only ones the public
// tf::tensor factory can allocate; custom dtypes require typed storage APIs.
template <typename Fn> void visit_storage(TensorBase *base, Fn &&fn) {
  if (!base)
    return;
  switch (base->getDataType()) {
  case DataType::tf_float32:
    fn(static_cast<Tensor<std::float32_t> *>(base));
    break;
  case DataType::tf_float64:
    fn(static_cast<Tensor<std::float64_t> *>(base));
    break;
  case DataType::tf_int32:
    fn(static_cast<Tensor<std::int32_t> *>(base));
    break;
  case DataType::tf_int64:
    fn(static_cast<Tensor<std::int64_t> *>(base));
    break;
  default:
    LOG(ERROR) << "Unsupported runtime tensor storage dtype '"
               << base->dtypeDescriptor().name << "'";
    break;
  }
}

template <typename From, typename T>
void init_from_doubles(Tensor<T> *typed, const From *src) {
  const unsigned n = typed->getNoOfElem();
  for (unsigned i = 0; i < n; ++i)
    typed->getData()[i] = static_cast<T>(src[i]);
}

// True only when `owner` is the registered owner of `storage`. Non-owning
// aliases share storage without appearing in tensor_nodes.
bool is_owner(const tf::tensor *owner, TensorBase *storage) {
  if (!storage)
    return false;
  auto it = tf::tensor_nodes.find(storage);
  return it != tf::tensor_nodes.end() && it->second == owner;
}

// Every TensorBase* entering a tf::tensor wrapper must agree with the wrapper's
// declared runtime dtype. Reject mismatches before any ownership change so a
// getPtr()/data<T>() cast can never reinterpret another dtype's storage.
void validate_storage_dtype(DataType declared, const TensorBase *storage) {
  if (!storage)
    return;
  const auto *expected = tf::dtype::descriptor_of(declared);
  const auto &actual = storage->dtypeDescriptor();
  const bool builtin_match = expected && expected->name == actual.name &&
                             storage->getDataType() == declared;
  // Custom dtypes share the tf_custom enum sentinel; their identity is the
  // registered descriptor name on the concrete storage.
  const bool custom_match =
      declared == DataType::tf_custom &&
      storage->getDataType() == DataType::tf_custom &&
      tf::dtype::descriptor_of(actual.name) != nullptr;
  if (!builtin_match && !custom_match)
    throw std::invalid_argument(
        "tf::tensor dtype mismatch: wrapper declares '" +
        (expected ? std::string(expected->name) : std::string("tf_custom")) +
        "' but storage has '" + std::string(actual.name) + "'");
}

// Drop the destination's previous storage, deleting it only when this wrapper
// is its registered owner. A non-owning alias detaches without disturbing the
// actual owner or deleting shared storage. The tensor_to_be_spared tombstone is
// preserved so graph teardown cannot double-delete released storage.
void detach_previous_storage(tf::tensor *owner) { owner->setPtr(nullptr); }

void adopt_storage(tf::tensor *owner, TensorBase *storage) {
  validate_storage_dtype(owner->dt_type, storage);
  TensorBase *old = owner->base_ptr();
  if (old == storage) {
    // Re-adopting the same storage must not delete it.
    if (is_owner(owner, storage))
      tf::tensor_to_be_spared.insert(storage);
    return;
  }
  detach_previous_storage(owner);
  owner->setPtr(storage);
  if (storage && !tf::tensor_nodes.contains(storage)) {
    tf::tensor_nodes[storage] = owner;
    tf::tensor_to_be_spared.insert(storage);
  }
}

} // namespace

std::size_t tf::released_tensor_count() noexcept {
  return tensor_release_count;
}

// --- Default Constructor
tf::tensor::tensor() : ptr(nullptr), dt_type(DataType::tf_float64) {}

tf::tensor::tensor(DataType dt_type, const TensorBase *ptr) : dt_type(dt_type) {
  adopt_storage(this, const_cast<TensorBase *>(ptr));
}

// --- Copy constructor (non-owning alias)
tf::tensor::tensor(const tensor &other) {
  this->activateGraphSession = other.activateGraphSession;
  dt_type = other.dt_type;
  this->ptr = other.ptr;
}

// --- Copy assignment (non-owning alias; releases destination-owned storage)
tf::tensor &tf::tensor::operator=(const tensor &other) {
  if (this != &other) {
    validate_storage_dtype(other.dt_type, other.ptr);
    if (this->ptr == other.ptr) {
      // Same storage: preserve the existing owner registration.
      this->activateGraphSession = other.activateGraphSession;
      this->dt_type = other.dt_type;
      return *this;
    }
    detach_previous_storage(this);
    this->activateGraphSession = other.activateGraphSession;
    this->ptr = other.ptr;
    this->dt_type = other.dt_type;
  }
  return *this;
}

// --- Move constructor
tf::tensor::tensor(tensor &&other) noexcept {
  this->activateGraphSession = other.activateGraphSession;
  this->dt_type = other.dt_type;
  this->ptr = other.ptr;
  if (this->ptr) {
    auto it = tf::tensor_nodes.find(this->ptr);
    if (it != tf::tensor_nodes.end() && it->second == &other)
      it->second = this; // steal ownership of the TensorBase
  }
  other.ptr = nullptr;
}

// --- Move assignment
tf::tensor &tf::tensor::operator=(tensor &&other) noexcept {
  if (this != &other) {
    if (this->ptr == other.ptr) {
      // Both wrappers share storage; keep ownership and just drop the source.
      this->activateGraphSession = other.activateGraphSession;
      other.ptr = nullptr;
      return *this;
    }
    detach_previous_storage(this);
    this->activateGraphSession = other.activateGraphSession;
    this->dt_type = other.dt_type;
    this->ptr = other.ptr;
    if (this->ptr) {
      auto it = tf::tensor_nodes.find(this->ptr);
      if (it != tf::tensor_nodes.end() && it->second == &other)
        it->second = this;
    }
    other.ptr = nullptr;
  }

  return *this;
}

// --- Destructor
tf::tensor::~tensor() { detach_previous_storage(this); }

void tf::tensor::assign_pointer(std::vector<unsigned> dimensions) {

  const auto *desc = tf::dtype::descriptor_of(this->dt_type);
  if (!desc || this->dt_type == DataType::tf_custom) {
    LOG(ERROR) << "Unknown or non-enum-identified dtype requested for tensor "
                  "allocation";
    return;
  }

  std::unique_ptr<TensorBase> storage =
      make_tensor_storage(this->dt_type, static_cast<unsigned>(dimensions.size()),
                          dimensions.data());
  if (!storage) {
    LOG(ERROR) << "Tensor allocation currently unsupported for dtype '"
               << desc->name << "'";
    detach_previous_storage(this);
    return;
  }

  adopt_storage(this, storage.release());
}

void tf::tensor::assign_ptr(void *ptr) {
  // Legacy compatibility: callers must provide a TensorBase* matching dt_type.
  // The assignment stays non-owning (no tensor_nodes registration), but any
  // storage previously owned by this wrapper is released first.
  auto *typed = static_cast<TensorBase *>(ptr);
  validate_storage_dtype(this->dt_type, typed);
  if (typed == this->ptr)
    return;
  detach_previous_storage(this);
  this->ptr = typed;
}

Tensor<std::float64_t> *tf::tensor::getPtr() const {
  // Compatibility adapter for existing float64 graph/ops code. Must not
  // dereference ptr: Model/backtracking compares stale alias pointer values to
  // detect dropped producers. Use wrapper dtype metadata as the guard so
  // non-float64 tensors are not reinterpreted as Tensor<double>.
  if (!this->ptr)
    return nullptr;
  if (this->dt_type != DataType::tf_float64)
    return nullptr;
  return static_cast<Tensor<std::float64_t> *>(this->ptr);
}

const void tf::tensor::setPtr(TensorBase *ptr) {
  validate_storage_dtype(this->dt_type, ptr);
  TensorBase *old = this->ptr;
  if (old == ptr)
    return;
  if (is_owner(this, old)) {
    tf::tensor_nodes.erase(old);
    delete old;
  }
  this->ptr = ptr;
}

void tf::tensor::release() noexcept {
  if (!this->ptr)
    return;

  auto owner = tf::tensor_nodes.find(this->ptr);
  if (owner != tf::tensor_nodes.end() && owner->second == this) {
    tf::tensor_nodes.erase(owner);
    // Keep the spare-set entry as a tombstone. Graph teardown uses that set to
    // avoid deleting tensors already released by their API wrapper; erasing it
    // here would turn a live graph's later teardown into a double delete.
    delete this->ptr;
    ++tensor_release_count;
  }
  this->ptr = nullptr;
}

unsigned tf::tensor::getNoOfDimensions() const {
  return this->ptr->getNoOfDimensions();
}

const unsigned *tf::tensor::getDimensions() const {
  return this->ptr->getDimensions();
}

const unsigned *tf::tensor::getStrides() const {
  return this->ptr ? this->ptr->getStrides() : nullptr;
}

unsigned tf::tensor::getNoOfElem() { return this->ptr->getNoOfElem(); }

std::string_view tf::tensor::dtype_name() const {
  if (!this->ptr)
    return {};
  return this->ptr->dtypeDescriptor().name;
}

const tf::dtype::descriptor *tf::tensor::dtype_descriptor() const {
  if (!this->ptr)
    return nullptr;
  return &this->ptr->dtypeDescriptor();
}

TensorBase::storage_device tf::tensor::device() const {
  return this->ptr ? this->ptr->getDevice()
                   : TensorBase::storage_device::cpu;
}


void tf::tensor::tf_create(std::vector<unsigned> dimensions, DataType d_type) {
  this->dt_type = d_type;
  assign_pointer(dimensions);
}

tf::tensor tf::tensor::copy() const {
  tf::tensor new_tensor;
  new_tensor.dt_type = this->dt_type;
  std::unique_ptr<TensorBase> cloned;
  visit_storage(this->ptr, [&](auto *typed) {
    cloned = std::make_unique<std::remove_pointer_t<decltype(typed)>>(*typed);
  });
  adopt_storage(&new_tensor, cloned.release());
  return new_tensor;
}

void tf::tensor::tensor_of(double low_limit, double upper_limit) {
  visit_storage(this->ptr, [&](auto *typed) {
    typed->initRandData(low_limit, upper_limit);
  });
}

void tf::tensor::tensor_of(std::float64_t *data) {
  if (!data) {
    LOG(ERROR) << "Null data pointer!";
    return;
  }
  visit_storage(this->ptr, [&](auto *typed) {
    init_from_doubles(typed, data);
  });
}

void tf::tensor::print_data() const {
  visit_storage(const_cast<TensorBase *>(this->ptr),
                [](auto *typed) { typed->printData(); });
}

void tf::tensor::print_dimension() {
  visit_storage(this->ptr, [](auto *typed) { typed->printDimensions(); });
}

void tf::tensor::reshape(std::vector<unsigned> dimensions) {
  visit_storage(this->ptr, [&](auto *typed) {
    typed->reshape(static_cast<unsigned>(dimensions.size()), dimensions.data());
  });
}
// --- Utilty ---


void tf::tensor::gradient_required(bool is_grad_required) {
  visit_storage(this->ptr, [&](auto *typed) {
    typed->gradientRequired(is_grad_required);
  });
}

// -------------- Graph Context ------------
tf::graph_context::graph_context() { this->graph_ctx = new GraphContext(); }

tf::graph_context::~graph_context() {
  // std::unordered_set<Tensor<std::float64_t> *> tensor_nodes_to_be_spared;
  // for (auto tensor : tf::tensor_nodes) {
  //   tensor_nodes_to_be_spared.insert(tensor.first);
  //   std::cout << tensor.first << ", ";
  // }
  // std::cout << std::endl;
  graph_ctx->tensor_to_be_spared(tf::tensor_to_be_spared);
  delete graph_ctx;
}

tf::tensor tf::graph_context::get_gradient(tensor &a) {
  TensorBase *temp_ptr =
      static_cast<GraphContext *>(this->graph_ctx)
          ->graph_get_gradient(a.getPtr());

  tensor output(a.dt_type, temp_ptr);
  // tensor_nodes.erase(output.getPtr());

  return output;
}

void tf::graph_context::run() {
  static_cast<GraphContext *>(this->graph_ctx)->run();
}

std::string_view tf::graph_context::graph_dtype_name() const {
  return static_cast<const GraphContext *>(this->graph_ctx)->dtype_name();
}

void tf::graph_context::initialize_gradient() {
  static_cast<GraphContext *>(this->graph_ctx)->graph_initialize_gradient();
}

void tf::graph_context::inject_gradient(tf::tensor injection_for,
                                        tf::tensor injection_gradient) {
  static_cast<GraphContext *>(this->graph_ctx)
      ->inject_gradient(injection_for.getPtr(), injection_gradient.getPtr());
}

void tf::graph_context::compute_gradient() {
  static_cast<GraphContext *>(this->graph_ctx)->graph_compute_gradeint();
}
// -------------- Graph Context ------------

// --- Layers ---
// Public layer API implementations live in api/layer_api.cpp, built as the
// separate layer_api target that Model and Callback can link directly.
// --- End of Layers ---

// --- Model ---

tf::model::model(const std::vector<tf::tensor> &inputs,
                 const std::vector<tf::tensor> &outputs) {
  this->model_ptr = new Model(inputs, outputs);
}

tf::model::~model() { delete model_ptr; }

tf::history_container
tf::model::fit(const std::vector<tf::tensor> &inputs,
               const std::vector<tf::tensor> &outputs,
               std::vector<tf::callback::callback> callbacks,
               unsigned epochs, unsigned batch_size,
               const std::vector<tf::tensor> &validation_datas,
               unsigned verbose, bool training) {

  return this->model_ptr->fit(*this, inputs, outputs, validation_datas, epochs,
                              batch_size, callbacks, verbose, training);
}

std::vector<tf::tensor>
tf::model::predict(const std::vector<tf::tensor> inputs) {

  return this->model_ptr->predict(inputs);
}

void tf::model::shuffle(bool shuffle) { model_ptr->shuffle(shuffle); }

void tf::model::compile(std::string_view optimizer_type,
                        std::string_view loss_type) {
  this->model_ptr->compile(optimizer_type, loss_type);
}

void tf::model::compile(const tf::optimizer::optimizer &optimizer,
                        std::string_view loss_type) {
  this->model_ptr->compile(optimizer, loss_type);
}

tf::loss::loss tf::model::get_model_loss(tf::tensor output) const {
  return this->model_ptr->getModelLoss(output.getPtr());
}

std::vector<std::uint64_t> tf::model::get_layers() const {
  return model_ptr->getLayers();
}

std::vector<tf::loss::loss_id> tf::model::get_losses() const {
  return model_ptr->getLosses();
}

// Defined here so callback_api.cpp never needs the internal Model definition.
bool tf::callback::callback::call_on_training_begin(
    const tf::model &model) const {
  return call_on_training_begin(
      tf::callback::context{model.get_layers(), model.get_losses()});
}
// --- End Model ---

// --- History ---

void tf::history_container::record_history_on_batch_end(
    unsigned const epoch_no, const std::vector<tf::loss::loss_id> losses) {
  std::float64_t batch_total_loss(0.0);

  if (this->batch_history["loss"].size() == epoch_no)
    this->batch_history["loss"].resize(epoch_no + 1);

  for (tf::loss::loss_id id : losses)
    if (const tf::loss::loss loss = tf::loss::loss::from_id(id))
      batch_total_loss += loss.get_loss();

  this->batch_history["loss"][epoch_no].push_back(batch_total_loss);
}

void tf::history_container::record_history_on_epoch_end(
    std::unordered_map<std::string, std::float64_t> epoch_loss) {

  for (const auto &[key, value] : epoch_loss) {
    history["loss"][key].push_back(value);
  }
}

// --- End History ---

// --- Optimizer ---
tf::optimizer::optimizer::optimizer(std::string_view type_name)
    : optimizer(OptimizerRegistry::instance().create(std::string(type_name))) {}

tf::optimizer::optimizer::optimizer(std::string_view type_name,
                                    const config &cfg)
    : optimizer(
          OptimizerRegistry::instance().create(std::string(type_name), cfg)) {}

tf::optimizer::optimizer::optimizer(std::shared_ptr<Optimizer> owned)
    : optimizer_ptr_(std::move(owned)) {}

void tf::optimizer::optimizer::create_parameter_update_graph(
    tf::tensor param, tf::tensor &update_param,
    tf::tensor gradient_param) const {
  // Tensor copies are non-owning aliases. Do not move them into the facade:
  // a move transfers global tensor ownership to a short-lived local wrapper,
  // which would delete the underlying tensor when the call returns.
  OptimizerRegistry::instance().createParameterUpdateGraph(
      this->optimizer_ptr_, param, update_param, gradient_param);
}

void tf::optimizer::optimizer::execute() const {
  OptimizerRegistry::instance().execute(this->optimizer_ptr_);
}

void tf::optimizer::optimizer::reset_update_graph() const {
  OptimizerRegistry::instance().reset(this->optimizer_ptr_);
}

std::unordered_set<std::string>
tf::optimizer::optimizer::parameterNames() const {
  return OptimizerRegistry::instance().optimizerParameterNames(
      this->optimizer_ptr_);
}

std::vector<tf::tensor>
tf::optimizer::optimizer::getParameter(std::string_view name) const {
  return OptimizerRegistry::instance().optimizerParameters(this->optimizer_ptr_,
                                                           name);
}

void tf::optimizer::optimizer::setParameter(
    std::string_view name, const OptimizerParameterValue &value) {
  if (!this->optimizer_ptr_)
    return;
  // Dispatch on the canonical type rather than the construction key so that
  // alias-registered optimizers find their registered setter.
  OptimizerRegistry::instance().setParameter(std::string(this->type()),
                                             this->optimizer_ptr_,
                                             std::string(name), value);
}

std::string_view tf::optimizer::optimizer::type() const {
  return OptimizerRegistry::instance().typeOf(this->optimizer_ptr_);
}

tf::optimizer::optimizer_id tf::optimizer::optimizer::id() const {
  return OptimizerRegistry::instance().idOf(this->optimizer_ptr_);
}

bool tf::optimizer::optimizer::valid() const {
  return static_cast<bool>(*this);
}

tf::optimizer::optimizer::operator bool() const {
  return static_cast<bool>(this->optimizer_ptr_);
}

// --- End Optimizer ---

// --- Losses ---
tf::loss::loss::loss(std::string_view type_name)
    : loss(type_name, LossConfig{}) {}

tf::loss::loss::loss(std::string_view type_name, const tf::loss::config &config)
    : loss_ptr_(
          LossRegistry::instance().create(std::string(type_name), config)) {}

tf::loss::loss::loss(std::shared_ptr<Loss> owned)
    : loss_ptr_(std::move(owned)) {}

void tf::loss::loss::forward(std::vector<tf::tensor *> inputs,
                             unsigned batch_size) {
  LossRegistry::instance().forward(this->loss_ptr_, inputs, batch_size);
}

void tf::loss::loss::backward() {
  LossRegistry::instance().backward(this->loss_ptr_);
}

std::float64_t
tf::loss::loss::calculate(std::vector<tf::tensor> &predicted_output,
                          std::vector<tf::tensor> &target_output) {
  return LossRegistry::instance().calculate(this->loss_ptr_, predicted_output,
                                            target_output);
}

std::float64_t tf::loss::loss::get_loss() const {
  return LossRegistry::instance().scalerLoss(this->loss_ptr_);
}

std::string tf::loss::loss::get_loss_name() {
  return LossRegistry::instance().lossName(this->loss_ptr_);
}

unsigned tf::loss::loss::get_no_of_inputs() {
  return LossRegistry::instance().noOfInputs(this->loss_ptr_);
}

void tf::loss::loss::set_target_output(std::vector<tf::tensor> target_output) {
  LossRegistry::instance().setTargetOutput(this->loss_ptr_,
                                           std::move(target_output));
}

std::unordered_set<std::string> tf::loss::loss::parameterNames() const {
  return LossRegistry::instance().lossParameterNames(this->loss_ptr_);
}

std::vector<tf::tensor>
tf::loss::loss::getParameter(std::string_view name) const {
  return ld::detail::copy_output_tensors(
      LossRegistry::instance().lossParameters(this->loss_ptr_, name));
}

void tf::loss::loss::setParameter(std::string_view name,
                                  const LossParameterValue &value) {
  if (!this->loss_ptr_)
    return;
  // Dispatch on the canonical type rather than the construction key so that
  // alias-registered losses find their registered setter.
  LossRegistry::instance().setParameter(
      std::string(this->type()), this->loss_ptr_, std::string(name), value);
}

std::string_view tf::loss::loss::type() const {
  return LossRegistry::instance().typeOf(this->loss_ptr_);
}

tf::loss::loss_id tf::loss::loss::id() const {
  return LossRegistry::instance().idOf(this->loss_ptr_);
}

bool tf::loss::loss::valid() const { return static_cast<bool>(*this); }

tf::loss::loss::operator bool() const {
  return static_cast<bool>(this->loss_ptr_);
}

tf::loss::squared_error::squared_error(
    std::vector<Tensor<std::float64_t> *> input_preds, std::string loss_name)
    : loss(tf::loss::type::squared_error,
           makeLossConfig(input_preds, loss_name)) {}

tf::loss::categorical_cross_entropy::categorical_cross_entropy(
    std::vector<Tensor<std::float64_t> *> input_preds, std::string loss_name)
    : loss(tf::loss::type::categorical_cross_entropy,
           makeLossConfig(input_preds, loss_name)) {}
// --- End Losses --
