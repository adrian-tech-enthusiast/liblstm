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
 * @brief A layer: weights and a bias, each with its gradient. A gate of a cell has one, and so has
 *   the output of a model.
 */

#ifndef LAYER_H
#define LAYER_H

#include <stddef.h>
#include <allocator_arrays.h>
#include <parameter.h>
#include <prng.h>
#include "../include/lstm_status_codes.h"

/**
 * How many arrays a layer has.
 */
#define LSTM_LAYER_ARRAYS 4

/**
 * How many blocks of parameters a layer has: its weights and its bias.
 */
#define LSTM_LAYER_BLOCKS 2

/**
 * A layer. It gives output_size sums of what it reads: W * x + b.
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
 * List the arrays of a layer, for the call that makes them and for the one that frees them.
 *
 * @param struct lstm_layer *layer
 *   The layer, whose two sizes are set.
 * @param struct allocator_array *arrays_out
 *   Receives LSTM_LAYER_ARRAYS arrays.
 */
void lstm_internal_layer_list_arrays(struct lstm_layer *layer, struct allocator_array *arrays_out);

/**
 * Draw the first weights, as lstm_model_create() says it.
 *
 * @param const struct lstm_layer *layer
 *   The layer, whose weights are written.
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
 * Calculate the sums of a layer: W * x + b.
 *
 * @param const struct lstm_layer *layer
 *   The layer.
 * @param const double *input
 *   What it reads, x.
 * @param double *sums_out
 *   Receives output_size sums.
 */
void lstm_internal_layer_sum(const struct lstm_layer *layer, const double *input, double *sums_out);

/**
 * Set the gradient of a layer to 0.
 *
 * @param const struct lstm_layer *layer
 *   The layer, whose gradient is written.
 */
void lstm_internal_layer_clear_gradient(const struct lstm_layer *layer);

/**
 * Add d * x' to the gradient by the weights, and d to the one by the bias.
 *
 * @param const struct lstm_layer *layer
 *   The layer, whose gradient grows.
 * @param const double *d_sums
 *   The gradient by the sums, d.
 * @param const double *input
 *   What the layer read, x.
 */
void lstm_internal_layer_add_gradient(const struct lstm_layer *layer, const double *d_sums, const double *input);

/**
 * Add W' * d to the gradient by some of the numbers that the layer read.
 *
 * @param const struct lstm_layer *layer
 *   The layer.
 * @param const double *d_sums
 *   The gradient by the sums, d.
 * @param size_t first
 *   The first of these numbers.
 * @param double *d_input
 *   The gradient by them, which grows.
 * @param size_t count
 *   How many of them there are.
 */
void lstm_internal_layer_add_input_gradient(const struct lstm_layer *layer, const double *d_sums, size_t first, double *d_input, size_t count);

/**
 * List the weights and the bias of a layer with their gradient, as "weight" and "bias".
 *
 * @param struct lstm_layer *layer
 *   The layer.
 * @param struct parameter_block *blocks_out
 *   Receives the blocks, or NULL to count them.
 * @param size_t room
 *   How many blocks fit there.
 *
 * @return size_t
 *   How many blocks there are, or 0 when they don't fit.
 */
size_t lstm_internal_layer_list_parameters(struct lstm_layer *layer, struct parameter_block *blocks_out, size_t room);

#endif // LAYER_H
