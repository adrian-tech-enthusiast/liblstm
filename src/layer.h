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
 * @file layer.h
 * @brief The dense layers of libdense, as a cell and a model use them, and the single layers that
 *   stand in them.
 */

#ifndef LAYER_H
#define LAYER_H

#include <stdbool.h>
#include <stddef.h>
#include <dense.h>
#include <parameter.h>
#include <prng.h>
#include "../include/lstm_status_codes.h"

/**
 * How many blocks of parameters a layer has: its weights and its bias.
 */
#define LSTM_LAYER_BLOCKS 2

/**
 * A layer, W * x + b, that stands in some of the outputs of a dense layer, or in all of them. The
 * numbers belong to the dense layer.
 */
struct lstm_layer {

  /**
   * How many numbers it reads: the columns of its weights.
   *
   * @var size_t input_size.
   */
  size_t input_size;

  /**
   * How many numbers it gives: the rows of its weights.
   *
   * @var size_t output_size.
   */
  size_t output_size;

  /**
   * The weights, W, one row after the other.
   *
   * @var double *weights.
   */
  double *weights;

  /**
   * The bias, b.
   *
   * @var double *bias.
   */
  double *bias;

  /**
   * The gradient by the weights.
   *
   * @var double *d_weights.
   */
  double *d_weights;

  /**
   * The gradient by the bias.
   *
   * @var double *d_bias.
   */
  double *d_bias;
};

/**
 * Create a dense layer whose weights and biases are 0.
 *
 * @param size_t input_size
 *   How many numbers it reads.
 * @param size_t output_size
 *   How many numbers it gives.
 * @param struct dense_layer **layer_out
 *   Receives the layer, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_layer_create(size_t input_size, size_t output_size, struct dense_layer **layer_out);

/**
 * Find the layer that stands in some of the outputs of a dense layer.
 *
 * @param struct dense_layer *dense
 *   The dense layer.
 * @param size_t first_output
 *   The first of the outputs.
 * @param size_t output_size
 *   How many there are.
 *
 * @return struct lstm_layer
 *   The way to its parameters.
 */
struct lstm_layer lstm_internal_layer_find(struct dense_layer *dense, size_t first_output, size_t output_size);

/**
 * Send rows forward through a dense layer.
 *
 * @param const struct dense_layer *dense
 *   The dense layer.
 * @param const struct dense_forward_pass *pass
 *   The rows. Their arrays belong to a cell or a model, so they are there, and lie apart.
 */
void lstm_internal_layer_go_forward(const struct dense_layer *dense, const struct dense_forward_pass *pass);

/**
 * Send the gradient of rows back through a dense layer, and add to the gradient that it has.
 *
 * @param struct dense_layer *dense
 *   The dense layer.
 * @param const struct dense_backward_pass *pass
 *   The rows. Their arrays belong to a cell or a model, so they are there, and lie apart.
 */
void lstm_internal_layer_go_back(struct dense_layer *dense, const struct dense_backward_pass *pass);

/**
 * Tell whether the gradient of a layer is finite.
 *
 * @param const struct lstm_layer *layer
 *   The layer.
 *
 * @return bool
 *   True when every number of it is.
 */
bool lstm_internal_layer_has_finite_gradient(const struct lstm_layer *layer);

/**
 * Set the gradient of a layer to 0.
 *
 * @param const struct lstm_layer *layer
 *   The layer, whose gradient is written.
 */
void lstm_internal_layer_clear_gradient(const struct lstm_layer *layer);

/**
 * Draw the first weights of a layer. The bias stays as it is.
 *
 * @param const struct lstm_layer *layer
 *   The layer.
 * @param prng_uniform_function uniform
 *   The generator of the program.
 * @param void *context
 *   What the generator gets.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_CALLBACK_FAILED.
 */
enum lstm_status lstm_internal_layer_draw(const struct lstm_layer *layer, prng_uniform_function uniform, void *context);

/**
 * List the weights of a layer and its bias, each with its gradient.
 *
 * @param struct lstm_layer *layer
 *   The layer.
 * @param struct parameter_block *blocks_out
 *   Receives the blocks, or NULL.
 * @param size_t room
 *   How many blocks there is room for.
 *
 * @return size_t
 *   LSTM_LAYER_BLOCKS, or 0 for too little room.
 */
size_t lstm_internal_layer_list_parameters(struct lstm_layer *layer, struct parameter_block *blocks_out, size_t room);

#endif // LAYER_H
