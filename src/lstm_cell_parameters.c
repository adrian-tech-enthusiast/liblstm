/**
 * @file lstm_cell_parameters.c
 * @brief The weights and biases of a cell, and its gradient, which has a number for each of them. A cell
 *   creates both, its update and the gradient's limit walk through them, and the files write and read
 *   them.
 */

#include <math.h>
#include <allocator.h>
#include "lstm_cell_parameters.h"

/**
 * Which layer is the forget gate.
 */
#define FORGET_GATE 0

/**
 * The forget gate's bias in a new cell: the gate starts at sigmoid(1) = 0.73, and the cell remembers
 * before it has learned anything.
 */
#define FORGET_GATE_BIAS 1.0

/**
 * Tell whether every layer has its weights and its bias.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters.
 *
 * @return int
 *   1 when it has; 0 when one of them is NULL.
 */
static int has_all_layers(const struct lstm_cell_trainable_params *parameters) {
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    struct lstm_layer layer = lstm_internal_parameters_layer(parameters, i);
    if (layer.weights == NULL || layer.bias == NULL) {
      return 0;
    }
  }
  return 1;
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_internal_parameters_create(const struct lstm_cell *cell) {
  struct lstm_cell_trainable_params *parameters = allocator_allocate(1, sizeof *parameters);
  if (parameters == NULL) {
    return NULL;
  }

  // Each gate reads the input and the hidden state. A new matrix and a new vector hold zeros.
  int gate_columns = cell->input_size + cell->states_size;
  parameters->w_f = matrix_create(cell->states_size, gate_columns);
  parameters->b_f = vector_create(cell->states_size);
  parameters->w_i = matrix_create(cell->states_size, gate_columns);
  parameters->b_i = vector_create(cell->states_size);
  parameters->w_c = matrix_create(cell->states_size, gate_columns);
  parameters->b_c = vector_create(cell->states_size);
  parameters->w_o = matrix_create(cell->states_size, gate_columns);
  parameters->b_o = vector_create(cell->states_size);

  // The output reads the hidden state only.
  parameters->w_y = matrix_create(cell->output_size, cell->states_size);
  parameters->b_y = vector_create(cell->output_size);
  if (!has_all_layers(parameters)) {
    lstm_internal_parameters_destroy(parameters);
    return NULL;
  }
  return parameters;
}

/** {@inheritdoc} */
void lstm_internal_parameters_destroy(struct lstm_cell_trainable_params *parameters) {
  if (parameters == NULL) {
    return;
  }

  // Both functions do nothing for NULL.
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    struct lstm_layer layer = lstm_internal_parameters_layer(parameters, i);
    matrix_destroy(layer.weights);
    vector_destroy(layer.bias);
  }
  allocator_free(parameters);
}

/**
 * Draw a layer's weights evenly between -r and r, with r = sqrt(6 / (inputs + outputs)). The inputs are
 * the columns, and the outputs the rows.
 *
 * @param struct matrix *weights
 *   The weights.
 * @param vector_uniform_function uniform
 *   The caller's generator, which isn't NULL.
 * @param void *state
 *   The caller's state for the generator.
 */
static void draw_weights(struct matrix *weights, vector_uniform_function uniform, void *state) {
  double neighbour_count = (double)weights->columns + (double)weights->rows;
  double limit = sqrt(6.0 / neighbour_count);
  (void)matrix_fill_random(weights, -limit, limit, uniform, state); // It refuses only NULL.
}

/** {@inheritdoc} */
void lstm_internal_parameters_draw(struct lstm_cell_trainable_params *parameters, vector_uniform_function uniform, void *state) {
  // Always in this order, so that the same generator gives the same cell.
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    struct lstm_layer layer = lstm_internal_parameters_layer(parameters, i);
    draw_weights(layer.weights, uniform, state);
  }

  // The forget gate starts open. The other biases stay at zero.
  struct lstm_layer forget_gate = lstm_internal_parameters_layer(parameters, FORGET_GATE);
  (void)vector_fill(forget_gate.bias, FORGET_GATE_BIAS); // It refuses only NULL.
}

/** {@inheritdoc} */
struct lstm_layer lstm_internal_parameters_layer(const struct lstm_cell_trainable_params *parameters, int index) {
  const struct lstm_layer layers[LSTM_LAYER_COUNT] = {
    {.weights = parameters->w_f, .bias = parameters->b_f},
    {.weights = parameters->w_i, .bias = parameters->b_i},
    {.weights = parameters->w_c, .bias = parameters->b_c},
    {.weights = parameters->w_o, .bias = parameters->b_o},
    {.weights = parameters->w_y, .bias = parameters->b_y},
  };
  return layers[index];
}

/** {@inheritdoc} */
struct lstm_number_list lstm_internal_parameters_list(const struct lstm_cell_trainable_params *parameters, int index) {
  struct lstm_layer layer = lstm_internal_parameters_layer(parameters, index / 2);

  // An even index is the weights, and the odd one after it the bias.
  if (index % 2 == 0) {
    size_t weight_count = (size_t)layer.weights->rows * (size_t)layer.weights->columns;
    struct lstm_number_list weights = {.values = layer.weights->items, .count = weight_count};
    return weights;
  }
  struct lstm_number_list bias = {.values = layer.bias->items, .count = (size_t)layer.bias->capacity};
  return bias;
}

/** {@inheritdoc} */
void lstm_internal_parameters_clear(struct lstm_cell_trainable_params *parameters) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list list = lstm_internal_parameters_list(parameters, index);
    for (size_t i = 0; i < list.count; i++) {
      list.values[i] = 0.0;
    }
  }
}
