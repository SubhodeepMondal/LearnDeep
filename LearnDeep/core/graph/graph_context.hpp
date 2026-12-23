#ifndef GRAPH_CONTEXT
#define GRAPH_CONTEXT

// C++ Headers
#include <unordered_set>

// Library Headers
#include "graph_framework.hpp"
#include "graph_manager.hpp"

class GraphContext {
  Graph *graph;

public:
  GraphContext() {
    graph = new Graph;
    GraphManager::instance().pushGraph(graph);
  }

  ~GraphContext() {
    delete graph;
    graph = nullptr;
    GraphManager::instance().popGraph();
  }

  void run() { graph->compute(); }

  std::string_view dtype_name() const { return graph->dtype_name(); }

  std::vector<void *> get_data_nodes() { return graph->getDataNodes(); }

  void graph_compute_gradeint() { graph->computeGradient(); }

  TensorBase *graph_get_gradient(TensorBase *input_tensor) {
    return graph->getGradientTensor(input_tensor);
  }

  void graph_initialize_gradient() { graph->createGradientGraph(); }

  void inject_gradient(TensorBase *gradient_for,
                       TensorBase *injection_gradient) {
    graph->injectGradient(gradient_for, injection_gradient);
  }

  void tensor_to_be_spared(
      const std::unordered_set<TensorBase *> &tensors_to_be_spared) {
    graph->setTensorToBeSpared(tensors_to_be_spared);
  }
};

#endif // GRAPH_CONTEXT