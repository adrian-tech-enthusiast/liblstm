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
 * @file model.c
 * @brief The life of a model: a cell and an output layer, with the options of the program.
 */

#include <stdbool.h>
#include <allocator.h>
#include <allocator_arrays.h>
#include <allocator_size.h>
#include <num.h>
#include "../include/lstm_model.h"
#include "model.h"
#include "output.h"

/**
 * How many arrays a model has for its steps.
 */
#define STEP_ARRAYS 3

/**
 * Tell whether a model can have some options. The cell looks at its two sizes itself.
 *
 * @param const struct lstm_model_options *options
 *   The options, or NULL.
 *
 * @return bool
 *   True when it can.
 */
static bool are_options_allowed(const struct lstm_model_options *options) {
  if (options == NULL || options->output_size == 0 || !lstm_internal_output_is_known(options->output)) {
    return false;
  }

  // A NaN isn't 0 or more either.
  return num_is_finite_non_negative(options->learning_rate) && options->gradient_limit >= 0.0;
}

/**
 * List the arrays for the steps of a model.
 *
 * @param struct lstm_model *model
 *   The model, whose step_capacity is set.
 * @param struct allocator_array *arrays_out
 *   Receives STEP_ARRAYS arrays.
 */
static void list_step_arrays(struct lstm_model *model, struct allocator_array *arrays_out) {
  size_t value_count = allocator_size_multiply(model->step_capacity, model->options.output_size);
  arrays_out[0] = (struct allocator_array){.doubles = &model->raw_outputs, .count = value_count};
  arrays_out[1] = (struct allocator_array){.doubles = &model->outputs, .count = value_count};
  arrays_out[2] = (struct allocator_array){.doubles = &model->d_outputs, .count = value_count};
}

/**
 * Create the cell and the output layer of a model.
 *
 * @param struct lstm_model *model
 *   The model, whose options are set. It can be destroyed also after a failure.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
static enum lstm_status create_parts(struct lstm_model *model) {
  const struct lstm_cell_shape shape = {.input_size = model->options.input_size, .states_size = model->options.states_size};
  enum lstm_status status = lstm_internal_cell_create_zeros(&shape, &model->cell);
  if (status != LSTM_OK) {
    return status;
  }
  struct allocator_array arrays[LSTM_LAYER_ARRAYS];
  model->output_layer.input_size = model->options.states_size;
  model->output_layer.output_size = model->options.output_size;
  lstm_internal_layer_list_arrays(&model->output_layer, arrays);
  enum allocator_status array_status = allocator_create_arrays(arrays, LSTM_LAYER_ARRAYS);
  if (array_status == ALLOCATOR_TOO_LARGE) {
    return LSTM_TOO_LARGE;
  }
  return (array_status == ALLOCATOR_OK) ? LSTM_OK : LSTM_NO_MEMORY;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_model_create_zeros(const struct lstm_model_options *options, struct lstm_model **model_out) {
  *model_out = NULL;
  if (!are_options_allowed(options)) {
    return LSTM_BAD_ARGUMENT;
  }
  struct lstm_model *model = allocator_allocate_zeroed(1, sizeof(*model));
  if (model == NULL) {
    return LSTM_NO_MEMORY;
  }
  model->options = *options;
  enum lstm_status status = create_parts(model);
  if (status != LSTM_OK) {
    lstm_model_destroy(&model);
    return status;
  }
  *model_out = model;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_model_draw(const struct lstm_model *model, prng_uniform_function uniform, void *context) {
  enum lstm_status status = lstm_internal_cell_draw(model->cell, uniform, context);
  return (status == LSTM_OK) ? lstm_internal_layer_draw(&model->output_layer, uniform, context) : status;
}

/** {@inheritdoc} */
enum lstm_status lstm_model_create(const struct lstm_model_options *options, prng_uniform_function uniform, void *context, struct lstm_model **model_out) {
  if (model_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  *model_out = NULL;
  if (uniform == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = lstm_internal_model_create_zeros(options, model_out);
  if (status != LSTM_OK) {
    return status;
  }
  status = lstm_internal_model_draw(*model_out, uniform, context);
  if (status != LSTM_OK) {
    lstm_model_destroy(model_out);
  }
  return status;
}

/**
 * Free the memory for the steps of a model.
 *
 * @param struct lstm_model *model
 *   The model. Nobody may use its steps afterwards.
 */
static void free_steps(struct lstm_model *model) {
  struct allocator_array arrays[STEP_ARRAYS];
  list_step_arrays(model, arrays);
  allocator_free_arrays(arrays, STEP_ARRAYS);
}

/** {@inheritdoc} */
void lstm_model_destroy(struct lstm_model **model) {
  if (model == NULL || *model == NULL) {
    return;
  }
  free_steps(*model);
  struct allocator_array arrays[LSTM_LAYER_ARRAYS];
  lstm_internal_layer_list_arrays(&(*model)->output_layer, arrays);
  allocator_free_arrays(arrays, LSTM_LAYER_ARRAYS);
  lstm_cell_destroy(&(*model)->cell);
  allocator_free(*model);
  *model = NULL;
}

/** {@inheritdoc} */
struct lstm_model_options lstm_model_options(const struct lstm_model *model) {
  const struct lstm_model_options no_options = {.input_size = 0};
  return (model == NULL) ? no_options : model->options;
}

/** {@inheritdoc} */
enum lstm_status lstm_model_set_learning_rate(struct lstm_model *model, double learning_rate) {
  if (model == NULL || !num_is_finite_positive(learning_rate)) {
    return LSTM_BAD_ARGUMENT;
  }
  model->options.learning_rate = learning_rate;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_model_reserve(struct lstm_model *model, size_t step_count) {
  enum lstm_status status = lstm_internal_cell_reserve(model->cell, step_count);
  if (status != LSTM_OK || step_count <= model->step_capacity) {
    return status;
  }

  // The new memory comes first. So a model without enough memory can still run a short sequence.
  struct lstm_model longer = *model;
  longer.step_capacity = step_count;
  struct allocator_array arrays[STEP_ARRAYS];
  list_step_arrays(&longer, arrays);
  if (allocator_create_arrays(arrays, STEP_ARRAYS) != ALLOCATOR_OK) {
    return LSTM_NO_MEMORY;
  }
  free_steps(model);
  *model = longer;
  return LSTM_OK;
}

/**
 * Add the parameters of a model to a list.
 *
 * @param struct parameter_collector *collector
 *   The list.
 * @param void *context
 *   The model.
 */
static void collect_parameters(struct parameter_collector *collector, void *context) {
  struct lstm_model *model = context;
  struct parameter_part cell = parameter_begin_part(collector, "cell");
  cell.count = lstm_cell_list_parameters(model->cell, cell.blocks, cell.room);
  parameter_end_part(collector, &cell);
  struct parameter_part output = parameter_begin_part(collector, "output");
  output.count = lstm_internal_layer_list_parameters(&model->output_layer, output.blocks, output.room);
  parameter_end_part(collector, &output);
}

/** {@inheritdoc} */
size_t lstm_model_list_parameters(struct lstm_model *model, struct parameter_block *blocks_out, size_t room) {
  return (model == NULL) ? 0 : parameter_fill_list(collect_parameters, model, blocks_out, room);
}
