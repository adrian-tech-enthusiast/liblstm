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
 * @file layer.c
 * @brief A layer, W * x + b: its first weights, its sums, and the two gradients that go back
 *   through it.
 */

#include <math.h>
#include <stdbool.h>
#include <allocator_size.h>
#include <num.h>
#include "layer.h"

/** {@inheritdoc} */
void lstm_internal_layer_list_arrays(struct lstm_layer *layer, struct allocator_array *arrays_out) {
  size_t weight_count = allocator_size_multiply(layer->output_size, layer->input_size);
  arrays_out[0] = (struct allocator_array){.doubles = &layer->weights, .count = weight_count};
  arrays_out[1] = (struct allocator_array){.doubles = &layer->bias, .count = layer->output_size};
  arrays_out[2] = (struct allocator_array){.doubles = &layer->d_weights, .count = weight_count};
  arrays_out[3] = (struct allocator_array){.doubles = &layer->d_bias, .count = layer->output_size};
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_layer_draw(const struct lstm_layer *layer, prng_uniform_function uniform, void *context) {
  double neighbor_count = (double)layer->input_size + (double)layer->output_size;
  double limit = sqrt(6.0 / neighbor_count);
  enum prng_status status = prng_fill_between(uniform, context, -limit, limit, layer->weights, layer->output_size * layer->input_size);
  return (status == PRNG_OK) ? LSTM_OK : LSTM_CALLBACK_FAILED;
}

/** {@inheritdoc} */
void lstm_internal_layer_sum(const struct lstm_layer *layer, const double *input, double *sums_out) {
  for (size_t row = 0; row < layer->output_size; row++) {
    const double *weights = &layer->weights[row * layer->input_size];
    sums_out[row] = num_sum_products(0.0, weights, input, layer->input_size) + layer->bias[row];
  }
}

/** {@inheritdoc} */
void lstm_internal_layer_clear_gradient(const struct lstm_layer *layer) {
  num_clear(layer->d_weights, layer->output_size * layer->input_size);
  num_clear(layer->d_bias, layer->output_size);
}

/** {@inheritdoc} */
void lstm_internal_layer_add_gradient(const struct lstm_layer *layer, const double *d_sums, const double *input) {
  for (size_t row = 0; row < layer->output_size; row++) {
    num_add_multiple(d_sums[row], input, &layer->d_weights[row * layer->input_size], layer->input_size);
    layer->d_bias[row] += d_sums[row];
  }
}

/** {@inheritdoc} */
void lstm_internal_layer_add_input_gradient(const struct lstm_layer *layer, const double *d_sums, size_t first, double *d_input, size_t count) {
  const struct num_multiples rows = {.factors = d_sums, .factor_step = 1, .rows = &layer->weights[first], .row_step = layer->input_size, .row_count = layer->output_size};
  num_add_multiples(&rows, d_input, count);
}

/**
 * Add the weights and the bias of a layer to a list. Only the weights take a weight decay.
 *
 * @param struct parameter_collector *collector
 *   The list.
 * @param void *context
 *   The layer.
 */
static void collect_parameters(struct parameter_collector *collector, void *context) {
  const struct lstm_layer *layer = context;
  const struct parameter_block weight = {.name = "weight", .values = layer->weights, .gradient = layer->d_weights, .count = layer->output_size * layer->input_size, .takes_decay = true};
  const struct parameter_block bias = {.name = "bias", .values = layer->bias, .gradient = layer->d_bias, .count = layer->output_size};
  parameter_collect_block(collector, &weight);
  parameter_collect_block(collector, &bias);
}

/** {@inheritdoc} */
size_t lstm_internal_layer_list_parameters(struct lstm_layer *layer, struct parameter_block *blocks_out, size_t room) {
  return parameter_fill_list(collect_parameters, layer, blocks_out, room);
}
