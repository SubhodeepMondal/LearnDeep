// C++ Headers
#include <cstddef>
#include <stack>

// Thirdparty Headers
#include <absl/log/log.h>

// Library Leaders
#include <core/framework/NDynamicArray.h>
#include <core/framework/tensor_dtype.hpp>
#include <core/graph/graph_framework.hpp>
#include <core/ops/opskernel.h>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {

// Runtime dtype identity anchor for graphs with no data nodes yet.
constexpr std::string_view kDefaultGraphDtype = tf::dtype::names::tf_float64;

} // namespace

std::string functionsToString(Functions func) {
  switch (func) {
  case Functions::compute:
    return "compute";
    break;
  case Functions::search:
    return "search";
    break;
  case Functions::traverse:
    return "traverse";
    break;
  case Functions::release_resource:
    return "release resource";
    break;
  case Functions::reverse_mode_autodiff:
    return "reverse_mode_autodiff";
    break;
  default:
    return "Unknown";
    break;
  }
}

const tf::dtype::descriptor *Graph::dtype_descriptor() const {
  return tf::dtype::descriptor_of(dtype_name_.empty() ? kDefaultGraphDtype
                                                      : dtype_name_);
}

void Graph::register_dtype(TensorBase *t, const char *where) {
  if (!t)
    return;
  const std::string_view name = t->dtypeDescriptor().name;
  if (!tf::dtype::descriptor_of(name))
    throw std::runtime_error(std::string(where) + ": unknown dtype '" +
                             std::string(name) + "'");
  if (dtype_name_.empty()) {
    dtype_name_ = name;
  } else if (dtype_name_ != name) {
    throw std::runtime_error(std::string(where) + ": dtype mismatch (graph '" +
                             std::string(dtype_name_) + "', node '" +
                             std::string(name) + "')");
  }
}

Tensor<std::float64_t> *
Graph::require_float64_gradient(TensorBase *t, const char *where) const {
  if (!t)
    return nullptr;
  if (t->dtypeDescriptor().name != tf::dtype::names::tf_float64)
    throw std::runtime_error(std::string(where) + ": unsupported gradient dtype '" +
                             std::string(t->dtypeDescriptor().name) + "'");
  return static_cast<Tensor<std::float64_t> *>(t);
}

void Graph::addNode(TensorBase *input_node) {
  if (!input_node)
    return;
  register_dtype(input_node, "Graph::addNode");
  if (data_nodes.count(input_node) == 0) {
    data_nodes.insert(input_node);
    // Create a new node for the input tensor and add it to the graph
    node *new_node = new node(reinterpret_cast<unsigned long>(input_node),
                              type::data, input_node);
    graph[reinterpret_cast<unsigned long>(input_node)] = new_node;
    root_node->output_nodes.push_back(new_node);
  }
}
void Graph::addNode(Ops *ops) {
  if (ops_nodes.count(ops) == 0) {
    ops_nodes.insert(ops);
    node *new_node = new node(reinterpret_cast<unsigned long>(ops),
                              type::compute, nullptr, ops);
    graph[reinterpret_cast<unsigned long>(ops)] = new_node;
  }
}

void Graph::addEdge(TensorBase *src, Ops *dst) {
  node *src_node = graph[reinterpret_cast<unsigned long>(src)];
  node *dst_node = graph[reinterpret_cast<unsigned long>(dst)];
  if (src_node && dst_node) {
    src_node->output_nodes.push_back(dst_node);
    dst_node->input_nodes.push_back(src_node);
    root_node->eraseNodeFromOutput(dst_node); // Remove from root node's output
  }
}

void Graph::addEdge(Ops *src, TensorBase *dst) {
  node *src_node = graph[reinterpret_cast<unsigned long>(src)];
  node *dst_node = graph[reinterpret_cast<unsigned long>(dst)];
  if (src_node && dst_node) {
    src_node->output_nodes.push_back(dst_node);
    dst_node->input_nodes.push_back(src_node);
    root_node->eraseNodeFromOutput(dst_node); // Remove from root node's output
  }
}

void Graph::addGradientNode(TensorBase *input_node) {
  if (!input_node)
    return;
  register_dtype(input_node, "Graph::addGradientNode");
  if (!grad_data_nodes.count(input_node) && !data_nodes.count(input_node)) {
    grad_data_nodes.insert(input_node);
    // Create a new node for the input tensor and add it to the graph
    node *new_node = new node(reinterpret_cast<unsigned long>(input_node),
                              type::data, input_node);
    auto_diff_graph[reinterpret_cast<unsigned long>(input_node)] = new_node;
    gradient_root_node->output_nodes.push_back(new_node);
  }
}

void Graph::addGradientNode(Ops *ops) {
  if (grad_ops_nodes.count(ops) == 0) {
    grad_ops_nodes.insert(ops);
    node *new_node = new node(reinterpret_cast<unsigned long>(ops),
                              type::compute, nullptr, ops);
    auto_diff_graph[reinterpret_cast<unsigned long>(ops)] = new_node;
  }
}

void Graph::addGradientEdge(TensorBase *src, Ops *dst) {
  node *src_node = auto_diff_graph[reinterpret_cast<unsigned long>(src)];
  node *dst_node = auto_diff_graph[reinterpret_cast<unsigned long>(dst)];
  if (src_node && dst_node) {
    src_node->output_nodes.push_back(dst_node);
    dst_node->input_nodes.push_back(src_node);
    gradient_root_node->eraseNodeFromOutput(
        dst_node); // Remove from root node's output
  }
}

void Graph::addGradientEdge(Ops *src, TensorBase *dst) {
  node *src_node = auto_diff_graph[reinterpret_cast<unsigned long>(src)];
  node *dst_node = auto_diff_graph[reinterpret_cast<unsigned long>(dst)];
  if (src_node && dst_node) {
    src_node->output_nodes.push_back(dst_node);
    dst_node->input_nodes.push_back(src_node);
    gradient_root_node->eraseNodeFromOutput(
        dst_node); // Remove from root node's output
  }
}

void Graph::bfs(node *start_node, std::unordered_set<node *> &visited,
                Functions func) {
  std::queue<node *> queue;
  queue.push(start_node);
  visited.insert(start_node);

  while (!queue.empty()) {
    node *current = queue.front();
    queue.pop();

    switch (func) {
    case Functions::compute:
      if (current->node_type == type::compute) {
        current->ops->compute();
      }
      break;
    case Functions::traverse:
      if (current->node_type == type::data)
        current->tensor->printData();
      break;
    default:
      break;
    }

    for (auto &input : current->output_nodes) {
      if (visited.count(input) == 0) {
        visited.insert(input);
        queue.push(input);
      }
    }
  }
}

void Graph::dfs(node *start_node, std::unordered_set<node *> &visited,
                Functions func) {
  if (visited.count(start_node) == 0) {
    visited.insert(start_node);
    switch (func) {
    case Functions::compute: {
      if (start_node->node_type == type::compute) {
        LOG(INFO) << "Computing node with ID: " << start_node->node_id;
        start_node->ops->compute(); // Execute the node's logic
      } else {
        LOG(INFO) << "Skipping data node with ID: " << start_node->node_id;
      }
      break;
    }
    case Functions::traverse: {
      if (start_node->node_type == type::data) {
        LOG(INFO) << "Printing node with ID: " << start_node->node_id;
        start_node->tensor->printData();
      } else {
        LOG(INFO) << "Skipping compute node with ID: " << start_node->node_id;
      }
      break;
    }
    case Functions::release_resource:
      start_node->release_resources();
      break;
    case Functions::reverse_mode_autodiff: {
      if (start_node->node_type == type::compute) {
        LOG(INFO) << "Adding node with ID: " << start_node->node_id;
        LOG(INFO) << " for gradient calculation\n";
        ops_stack.push(start_node);
      }
      break;
    }
    default:
      std::cerr << "Unknown Operation for Graph: " << functionsToString(func)
                << "\n";
      break;
    }

    for (auto &input : start_node->output_nodes) {
      dfs(input, visited, func);
    }
  }
}

void Graph::compute() {
  if (!is_valid_graph) {
    std::cerr << "Graph is not valid for computation.\n";
    return;
  }

  topo_schedule_ops(ops_nodes, graph);
  while (!ops_stack.empty()) {
    ops_stack.top()->ops->compute();
    ops_stack.pop();
  }
}

void Graph::computeGradient() {
  if (!is_valid_graph) {
    std::cerr << "Graph is not valid for computation.\n";
    return;
  }

  topo_schedule_ops(grad_ops_nodes, auto_diff_graph);

  while (!ops_stack.empty()) {
    ops_stack.top()->ops->compute();
    ops_stack.pop();
  }
}

std::vector<void *> Graph::getDataNodes() {
  std::vector<void *> dataNodes;
  for (auto items : data_nodes) {
    dataNodes.push_back(static_cast<void *>(items));
  }
  for (auto grad_data_node : grad_data_nodes)
    if (!data_nodes.count(grad_data_node))
      dataNodes.push_back(static_cast<void *>(grad_data_node));
  return dataNodes;
}

void Graph::createGradientGraph() {
  if (!is_valid_graph) {
    std::cerr << "Graph is not valid for reverse mode autodiff.\n";
    return;
  }

  // Backward kernels are selected by op and dtype. Reject unsupported gradient
  // dtypes before allocating gradient tensors; registering a dtype for storage
  // or forward kernels does not make it differentiable.
  const std::string_view graph_dtype =
      dtype_name_.empty() ? kDefaultGraphDtype : dtype_name_;
  for (Ops *op : ops_nodes) {
    const auto contract = op->dtype_constraints();
    if (!contract.supports_gradient_dtype(graph_dtype))
      throw std::runtime_error(
          "Graph::createGradientGraph: unsupported gradient dtype '" +
          std::string(graph_dtype) + "' for op '" +
          std::string(contract.operation.empty() ? "unknown"
                                                 : contract.operation) +
          "'");
  }

  std::unordered_set<node *> visited;
  dfs(root_node, visited, Functions::reverse_mode_autodiff);

  while (!ops_stack.empty()) {
    ops_stack.top()->ops->addGradGraph(this);
    ops_stack.pop();
  }
}

std::vector<Tensor<std::float64_t> *> Graph::getGradient(Ops *ops) {
  std::vector<Tensor<std::float64_t> *> gradient_tensors;
  auto graph_it = graph.find(reinterpret_cast<unsigned long>(ops));
  if (graph_it == graph.end() || !graph_it->second) {
    throw std::runtime_error("Graph::getGradient: op is not in forward graph");
  }

  if (graph_it->second->node_type == type::compute) {
    this->getIncomingGradientForOpsNode(graph_it->second, gradient_tensors);
  } else {
    LOG(FATAL) << "Fatal! Not a compute node to get a gradient tensor.\n";
  }
  return gradient_tensors;
}

void Graph::getIncomingGradientForOpsNode(
    node *ops_node, std::vector<Tensor<std::float64_t> *> &gradient_tensors) {

  //   [ node:data ]
  //         |
  // [output_nodes:ops]

  node *output_node_for_ops =
      ops_node->output_nodes[0]; // As ops node has only one output node

  auto node_output_tensor_long =
      reinterpret_cast<unsigned long>(output_node_for_ops->tensor);

  if (inject_gradient.find(node_output_tensor_long) != inject_gradient.end()) {
    gradient_tensors.push_back(require_float64_gradient(
        inject_gradient[node_output_tensor_long], "Graph::getGradient"));
  } else {

    if (output_node_for_ops->output_nodes.size()) {
      for (node *output : output_node_for_ops->output_nodes)
        if (output->node_type == type::compute)
          gradient_tensors.push_back(output->ops->getOutgoingGradientTensor(
              require_float64_gradient(output_node_for_ops->tensor,
                                       "Graph::getGradient")));
    }
  }
}

Tensor<std::float64_t> *
Graph::getGradientTensor(Tensor<std::float64_t> *input_tensor) {
  node *input_node = graph[reinterpret_cast<unsigned long>(input_tensor)];

  auto it = std::find(root_node->output_nodes.begin(),
                      root_node->output_nodes.end(), input_node);

  if (it != root_node->output_nodes.end()) {
    LOG(WARNING) << "This is parent data node,\nthere is no gradient "
                    "accumulation.\nso, gradient might be inconsistent.\n";
    node *ops_node = input_node->output_nodes[0];
    return require_float64_gradient(
        ops_node->ops->getOutgoingGradientTensor(input_tensor),
        "Graph::getGradientTensor");
  } else if (!input_node->output_nodes.size()) {
    LOG(INFO) << "This is an end node, this doesn't have any gradient\n";
    return nullptr;
  } else {
    node *ops_node = input_node->input_nodes[0];
    return require_float64_gradient(
        ops_node->ops->getIncomingGradientTensor(input_tensor),
        "Graph::getGradientTensor");
  }
}

void Graph::injectGradient(TensorBase *gradient_for,
                           TensorBase *injection_gradient) {
  auto find_data_node = data_nodes.find(gradient_for);
  if (find_data_node != data_nodes.end()) {
    if (injection_gradient && dtype_name_ != injection_gradient->dtypeDescriptor().name)
      throw std::runtime_error(
          "Graph::injectGradient: dtype mismatch (graph '" +
          std::string(dtype_name_) + "', gradient '" +
          std::string(injection_gradient->dtypeDescriptor().name) + "')");
    this->inject_gradient[reinterpret_cast<unsigned long>(gradient_for)] =
        injection_gradient;
  } else {
    std::cout
        << "Data node not found, gradient will be processed automatically.\n";
  }
}

void Graph::topo_schedule_ops(std::unordered_set<Ops *> ops_nodes,
                              std::unordered_map<unsigned long, node *> graph) {

  std::vector<Ops *> topo_order;
  // Clear previous stack
  while (!ops_stack.empty())
    ops_stack.pop();

  // Quick exit
  if (ops_nodes.empty()) {
    is_valid_graph = true;
    return;
  }

  // Validate every op's forward dtype capability before scheduling kernels.
  const std::string_view graph_dtype =
      dtype_name_.empty() ? kDefaultGraphDtype : dtype_name_;
  for (Ops *op : ops_nodes) {
    const auto contract = op->dtype_constraints();
    if (!contract.supports_dtype(graph_dtype))
      throw std::runtime_error(
          "topo_schedule_ops: unsupported dtype '" + std::string(graph_dtype) +
          "' for op '" +
          std::string(contract.operation.empty() ? "unknown"
                                                 : contract.operation) +
          "'");
  }

  // Map each tensor to the op that produced it (producer). A tensor may be a
  // data node (no producer).
  std::unordered_map<TensorBase *, Ops *> tensor_producer;
  for (Ops *op : ops_nodes) {
    // for (auto *out : op->outputs()) {
    // If two ops produce the same tensor pointer it's an error; otherwise
    // set producer.
    tensor_producer[op->getoutput()] = op;
    // }
  }

  // Build adjacency list between ops and indegree
  std::unordered_map<Ops *, std::vector<Ops *>>
      adj;                                 // op -> list of downstream ops
  std::unordered_map<Ops *, int> indegree; // op -> indegree count

  // initialize indegree to 0 for all ops
  for (Ops *op : ops_nodes)
    indegree[op] = 0;

  // For each op, look at its inputs; if input has a producer op P,
  // then add edge P -> op and increment indegree[op].
  for (Ops *op : ops_nodes) {
    for (auto *in_t : op->getinputs()) {
      auto it = tensor_producer.find(in_t);
      if (it != tensor_producer.end()) {
        Ops *producer = it->second;
        if (producer == op)
          continue; // self-produced input (possible in-place) skip
        adj[producer].push_back(op);
        indegree[op] += 1;
      } else {
        // input is a data node (leaf), no producer — not counted in indegree
      }
    }
  }

  // Kahn: push all ops with indegree == 0
  std::queue<Ops *> q;
  for (auto &p : indegree) {
    if (p.second == 0)
      q.push(p.first);
  }

  topo_order.reserve(ops_nodes.size());

  while (!q.empty()) {
    Ops *cur = q.front();
    q.pop();
    topo_order.push_back(cur);

    auto it = adj.find(cur);
    if (it != adj.end()) {
      for (Ops *nbr : it->second) {
        indegree[nbr] -= 1;
        if (indegree[nbr] == 0)
          q.push(nbr);
      }
    }
  }

  if (topo_order.size() != ops_nodes.size()) {
    // cycle detected
    is_valid_graph = false;
    throw std::runtime_error("topo_schedule_ops: cycle detected in ops graph");
  }

  // Put items into ops_stack in reverse order so top() gives the first op to
  // execute if you prefer stack-based execution. If you prefer executing in
  // order of topo_order[0] .. topo_order[n-1], skip reversal and push in that
  // order.
  for (auto it = topo_order.rbegin(); it != topo_order.rend(); ++it) {
    ops_stack.push(graph[reinterpret_cast<unsigned long>(*it)]);
  }

  is_valid_graph = true;

  // return topo_order;
}

void Graph::traverse() {
  if (is_valid_graph) {
    std::unordered_set<node *> visited;
    bfs(root_node, visited, Functions::traverse);
  } else {
    std::cerr << "Graph is not valid!";
  }
}

void Graph::traverseGradientGraph() {

  if (is_valid_graph) {
    std::unordered_set<node *> visited;
    bfs(gradient_root_node, visited, Functions::traverse);
  } else {
    std::cerr << "Graph is not valid!";
  }
}

Graph::~Graph() {
  if (!is_valid_graph) {
    LOG(ERROR) << "Graph is not valid!";
    return;
  }

  LOG(INFO) << "Total data node in graph: " << data_nodes.size() << "\n";
  for (TensorBase *data_node : data_nodes)
    if (!this->tensors_to_be_spared.count(data_node))
      delete data_node;

  LOG(INFO) << "Total ops node in graph: " << ops_nodes.size() << "\n";
  for (Ops *ops_node : ops_nodes)
    delete ops_node;

  for (auto nodes : graph)
    delete nodes.second;

  // deleting gradient graph
  LOG(INFO) << "Total data node in gradient graph: " << grad_data_nodes.size()
            << "\n";
  for (TensorBase *grad_data_node : grad_data_nodes)
    if (!data_nodes.count(grad_data_node))
      if (!this->tensors_to_be_spared.count(grad_data_node))
        delete grad_data_node;

  LOG(INFO) << "Total ops node in gradient graph: " << grad_ops_nodes.size()
            << "\n";
  for (Ops *grad_ops_node : grad_ops_nodes)
    delete grad_ops_node;

  for (auto nodes : auto_diff_graph)
    delete nodes.second;
}

void Graph::setTensorToBeSpared(
    const std::unordered_set<TensorBase *> &tensors_to_be_spared) {
  this->tensors_to_be_spared = tensors_to_be_spared;
}
