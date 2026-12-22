#ifndef GRAPH_FRAMEWORK_HPP
#define GRAPH_FRAMEWORK_HPP

// C++ Headers
#include <algorithm>
#include <iostream>
#include <queue>
#include <stdfloat>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// LearnDeep Library Headers
#include "graph_node.hpp"

enum class Functions {
  compute,
  search,
  traverse,
  release_resource,
  reverse_mode_autodiff
};

enum class Gradient_Injection_Method { automatic, forced };
std::string functionsToString(Functions func);

template <typename T> class Tensor;
class TensorBase;
namespace tf {
namespace dtype {
struct descriptor;
}
namespace ops {
class behavior;
} // namespace ops
} // namespace tf

// Stable alias used across graph/runtime code. The concrete contract is defined
// by <api/ops_api.h>; graph headers only need the incomplete type.
using Ops = tf::ops::behavior;

class Graph {
  std::unordered_set<TensorBase *> tensors_to_be_spared;
  std::unordered_set<TensorBase *> data_nodes;
  std::unordered_set<Ops *> ops_nodes;
  std::unordered_set<TensorBase *> grad_data_nodes;
  std::unordered_set<Ops *> grad_ops_nodes;
  std::unordered_map<unsigned long, node *> graph;
  std::unordered_map<unsigned long, node *> auto_diff_graph;
  std::unordered_map<unsigned long, TensorBase *> inject_gradient;
  std::stack<node *> ops_stack;
  std::string_view dtype_name_;
  bool is_valid_graph;
  bool release_graph_resource;
  bool release_autograd_graph_resoruce;

  node *root_node;
  node *gradient_root_node;
  node *gradient_ops_root_node;

  void register_dtype(TensorBase *t, const char *where);
  Tensor<std::float64_t> *require_float64_gradient(TensorBase *t,
                                                   const char *where) const;

  void dfs(node *start_node, std::unordered_set<node *> &visited,
           Functions func);

  void bfs(node *start_node, std::unordered_set<node *> &visited,
           Functions func);

public:
  Graph() {
    is_valid_graph = true;
    root_node = new node(0, type::root);
    gradient_root_node = new node(0, type::root);

    graph[0] = root_node;                    // 0 is root node id
    auto_diff_graph[0] = gradient_root_node; // 0 is gradient root node id
  }
  ~Graph();

  // Runtime dtype identity retained by data/gradient nodes (KAN-44 phase 8).
  std::string_view dtype_name() const { return dtype_name_; }
  const tf::dtype::descriptor *dtype_descriptor() const;

  void addNode(TensorBase *input_node);

  void addNode(Ops *ops);

  void addGradientNode(TensorBase *input_node);

  void addGradientNode(Ops *ops);

  void addEdge(TensorBase *src, Ops *dst);

  void addEdge(Ops *src, TensorBase *dst);

  void addGradientEdge(TensorBase *src, Ops *dst);

  void addGradientEdge(Ops *src, TensorBase *dst);

  void createGradientGraph();

  std::vector<Tensor<std::float64_t> *> getGradient(Ops *ops);

  void compute();

  void computeGradient();

  std::vector<void *> getDataNodes();

  void getIncomingGradientForOpsNode(
      node *ops, std::vector<Tensor<std::float64_t> *> &gradient_tensors);

  Tensor<std::float64_t> *
  getGradientTensor(Tensor<std::float64_t> *input_tensor);

  void injectGradient(TensorBase *gradient_for,
                      TensorBase *injection_gradient);

  void setTensorToBeSpared(
      const std::unordered_set<TensorBase *> &tensors_to_be_spared);

  void topo_schedule_ops(std::unordered_set<Ops *> ops_nodes,
                         std::unordered_map<unsigned long, node *> graph);

  void traverse();

  void traverseGradientGraph();

  void release_resources();
};

#endif // GRAPH_FRAMEWORK_HPP