/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file lstm_cell_parameters.c
 * @brief The weights and biases of a cell, and its gradient, which has a number for each of them. A
 *   cell creates both, its update and the gradient's limit walk through them, and the files write
 *   and read them.
 */

#include <math.h>
#include <allocator.h>
#include <num.h>
#include "lstm_cell_parameters.h"
#include "lstm_log.h"

/**
 * The forget gate's bias in a new cell: the gate starts at sigmoid(1) = 0.73, and the cell
 * remembers before it has learned anything.
 */
#define FORGET_GATE_BIAS 1.0

/** {@inheritdoc} */
int lstm_internal_parameters_are_complete(const struct lstm_cell_trainable_params *parameters) {
  if (parameters == NULL) {
    return 0;
  }
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    if (parameters->layers[i].weights == NULL || parameters->layers[i].bias == NULL) {
      return 0;
    }
  }
  return 1;
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params* lstm_internal_parameters_create(const struct lstm_cell *cell) {
  struct lstm_cell_trainable_params *parameters = allocator_allocate(1, sizeof(*parameters));
  if (parameters == NULL) {
    return NULL;
  }

  // Each gate reads the input and the hidden state. A new matrix and a new vector hold zeros.
  for (int gate = LSTM_FORGET_GATE; gate <= LSTM_OUTPUT_GATE; gate++) {
    parameters->layers[gate].weights = matrix_create(cell->states_size, cell->input_size + cell->states_size);
    parameters->layers[gate].bias = vector_create(cell->states_size);
  }

  // The output reads the hidden state only.
  parameters->layers[LSTM_CELL_OUTPUT].weights = matrix_create(cell->output_size, cell->states_size);
  parameters->layers[LSTM_CELL_OUTPUT].bias = vector_create(cell->output_size);
  if (!lstm_internal_parameters_are_complete(parameters)) {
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
    matrix_destroy(parameters->layers[i].weights);
    vector_destroy(parameters->layers[i].bias);
  }
  allocator_free(parameters);
}

/**
 * Draw a layer's weights evenly between -r and r, with r = sqrt(6 / (inputs + outputs)). The inputs
 * are the columns, and the outputs the rows.
 *
 * @param struct matrix *weights
 *   The weights.
 * @param vector_uniform_function uniform
 *   The caller's generator, which isn't NULL.
 * @param void *state
 *   The caller's state for the generator.
 *
 * @return int
 *   0 on success; otherwise 1, when the generator gives a number outside of [0, 1).
 */
static int draw_weights(struct matrix *weights, vector_uniform_function uniform, void *state) {
  double neighbor_count = (double)weights->columns + (double)weights->rows;
  double limit = sqrt(6.0 / neighbor_count);
  const struct random_fill fill = {.minimum = -limit, .maximum = limit, .uniform = uniform, .state = state};
  return matrix_fill_random(weights, &fill);
}

/** {@inheritdoc} */
int lstm_internal_parameters_draw(struct lstm_cell_trainable_params *parameters, vector_uniform_function uniform, void *state) {
  // Always in the order of the layers, so that the same generator gives the same cell.
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    if (draw_weights(parameters->layers[i].weights, uniform, state) != 0) {
      return lstm_internal_refuse("The generator for the first weights gave a number outside of [0, 1).");
    }
  }

  // The forget gate starts open. The other biases stay at zero.
  (void)vector_fill(parameters->layers[LSTM_FORGET_GATE].bias, FORGET_GATE_BIAS); // It refuses only NULL.
  return 0;
}

/** {@inheritdoc} */
struct lstm_number_list lstm_internal_parameters_list(const struct lstm_cell_trainable_params *parameters, int index) {
  struct lstm_layer layer = parameters->layers[index / 2];

  // An even index is the weights, and the odd one after it the bias.
  if (index % 2 == 0) {
    size_t weight_count = (size_t)layer.weights->rows * (size_t)layer.weights->columns;
    struct lstm_number_list weights = {.values = layer.weights->items, .count = weight_count};
    return weights;
  }
  struct lstm_number_list bias = {.values = layer.bias->items, .count = (size_t)layer.bias->count};
  return bias;
}

/** {@inheritdoc} */
int lstm_internal_parameters_are_finite(const struct lstm_cell_trainable_params *parameters) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list list = lstm_internal_parameters_list(parameters, index);
    if (!num_are_finite(list.values, list.count)) {
      return 0;
    }
  }
  return 1;
}

/** {@inheritdoc} */
void lstm_internal_parameters_clear(const struct lstm_cell_trainable_params *parameters) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list list = lstm_internal_parameters_list(parameters, index);
    num_fill(0.0, list.values, list.count);
  }
}
