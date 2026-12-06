#ifndef LEARNDEEP_BROADCAST_VALIDATION_HPP
#define LEARNDEEP_BROADCAST_VALIDATION_HPP

#include <stdexcept>
#include <string>

// Elementwise kernels align the second operand's axes with the leading axes
// of the first operand. Each second-operand dimension must therefore either
// match the corresponding first-operand dimension or be one.
template <typename TensorType>
void validate_elementwise_operands(TensorType *const *operands) {
  if (operands == nullptr || operands[0] == nullptr || operands[1] == nullptr)
    throw std::invalid_argument("elementwise operation requires two operands");

  const unsigned lhs_rank = operands[0]->getNoOfDimensions();
  const unsigned rhs_rank = operands[1]->getNoOfDimensions();
  if (rhs_rank > lhs_rank)
    throw std::invalid_argument(
        "second operand rank (" + std::to_string(rhs_rank) +
        ") cannot exceed first operand rank (" +
        std::to_string(lhs_rank) + ")");

  for (unsigned axis = 0; axis < rhs_rank; ++axis) {
    const unsigned lhs_size = operands[0]->getDimensions()[axis];
    const unsigned rhs_size = operands[1]->getDimensions()[axis];
    if (rhs_size != 1 && rhs_size != lhs_size)
      throw std::invalid_argument(
          "elementwise operand dimensions are not broadcast compatible");
  }
}

#endif // LEARNDEEP_BROADCAST_VALIDATION_HPP
