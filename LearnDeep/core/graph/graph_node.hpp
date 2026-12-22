#ifndef GRAPH_NODE_HPP
#define GRAPH_NODE_HPP

// C++ Headers
#include <stack>
#include <stdfloat>
#include <vector>

template <typename T> class Tensor;
namespace tf {
namespace ops {
class behavior;
} // namespace ops
} // namespace tf

// Stable alias used across graph/runtime code. The concrete contract is defined
// by <api/ops_api.h>; graph headers only need the incomplete type.
using Ops = tf::ops::behavior;
class Graph;

enum class type { data, compute, root };

typedef struct node {
public:
  unsigned long node_id; // Unique identifier for the node

  // node properties
  std::vector<node *> input_nodes;
  std::vector<node *> output_nodes;

  // node atributes
  Tensor<std::float64_t> *tensor;
  Ops *ops;

  type node_type;

  node(unsigned long id, type t, Tensor<std::float64_t> *input = nullptr,
       Ops *ops = nullptr)
      : node_id(id), node_type(t), tensor(input), ops(ops){};

  void eraseNodeFromOutput(node *n);

  void release_resources();
} node;
#endif