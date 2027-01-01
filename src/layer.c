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
 * @brief The dense layers of libdense, as a cell and a model use them, and the single layers that
 *   stand in them.
 */

#include <math.h>
#include <stdbool.h>
#include <num.h>
#include "layer.h"

/**
 * The places of the weights and of the bias in the list of a dense layer.
 */
#define WEIGHT_BLOCK 0
#define BIAS_BLOCK 1

/** {@inheritdoc} */
enum lstm_status lstm_internal_layer_create(size_t input_size, size_t output_size, struct dense_layer **layer_out) {
  const struct dense_shape shape = {.in_features = input_size, .out_features = output_size};
  enum dense_status status = dense_layer_create(&shape, layer_out);
  if (status == DENSE_TOO_LARGE) {
    return LSTM_TOO_LARGE;
  }
  return (status == DENSE_OK) ? LSTM_OK : LSTM_NO_MEMORY;
}

/** {@inheritdoc} */
struct lstm_layer lstm_internal_layer_find(struct dense_layer *dense, size_t first_output, size_t output_size) {
  struct parameter_block blocks[LSTM_LAYER_BLOCKS];
  size_t input_size = dense_layer_shape(dense).in_features;
  (void)dense_layer_list_parameters(dense, blocks, LSTM_LAYER_BLOCKS); // There is a layer, and room for both blocks.
  return (struct lstm_layer){
    .input_size = input_size,
    .output_size = output_size,
    .weights = &blocks[WEIGHT_BLOCK].values[first_output * input_size],
    .bias = &blocks[BIAS_BLOCK].values[first_output],
    .d_weights = &blocks[WEIGHT_BLOCK].gradient[first_output * input_size],
    .d_bias = &blocks[BIAS_BLOCK].gradient[first_output],
  };
}

/** {@inheritdoc} */
void lstm_internal_layer_go_forward(const struct dense_layer *dense, const struct dense_forward_pass *pass) {
  (void)dense_layer_forward(dense, pass); // It refuses only what no cell and no model hands over: a missing array, shared memory, and more rows than an array can have.
}

/** {@inheritdoc} */
void lstm_internal_layer_go_back(struct dense_layer *dense, const struct dense_backward_pass *pass) {
  (void)dense_layer_add_backward(dense, pass); // It refuses what dense_layer_forward() does, and no more.
}

/** {@inheritdoc} */
bool lstm_internal_layer_has_finite_gradient(const struct lstm_layer *layer) {
  return num_are_finite(layer->d_weights, layer->output_size * layer->input_size) && num_are_finite(layer->d_bias, layer->output_size);
}

/** {@inheritdoc} */
void lstm_internal_layer_clear_gradient(const struct lstm_layer *layer) {
  num_clear(layer->d_weights, layer->output_size * layer->input_size);
  num_clear(layer->d_bias, layer->output_size);
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_layer_draw(const struct lstm_layer *layer, prng_uniform_function uniform, void *context) {
  double neighbor_count = (double)layer->input_size + (double)layer->output_size;
  double limit = sqrt(6.0 / neighbor_count);
  enum prng_status status = prng_fill_between(uniform, context, -limit, limit, layer->weights, layer->output_size * layer->input_size);
  return (status == PRNG_OK) ? LSTM_OK : LSTM_CALLBACK_FAILED;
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
