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
 * @file file_weights.c
 * @brief The weights and the biases in a file: a list of rows, and a list of numbers, for each
 *   layer. Every number has as many digits as it needs to be read back exactly.
 */

#include <allocator.h>
#include <matrixmath_serializer.h>
#include "file.h"

/**
 * What the two members of a layer are called.
 */
struct layer_names {

  /**
   * The name of the weights.
   *
   * @var const char *weights.
   */
  const char *weights;

  /**
   * The name of the bias.
   *
   * @var const char *bias.
   */
  const char *bias;
};

/**
 * The names of the layers of a cell, each at its place of enum lstm_step_part. The candidate is
 * called c here.
 */
static const struct layer_names gate_names[LSTM_GATE_COUNT] = {
  [LSTM_STEP_FORGET_GATE] = {.weights = "w_f", .bias = "b_f"},
  [LSTM_STEP_INPUT_GATE] = {.weights = "w_i", .bias = "b_i"},
  [LSTM_STEP_CANDIDATE] = {.weights = "w_c", .bias = "b_c"},
  [LSTM_STEP_OUTPUT_GATE] = {.weights = "w_o", .bias = "b_o"},
};

/**
 * The names of the output of a model or of a pair.
 */
static const struct layer_names output_names = {.weights = "w_y", .bias = "b_y"};

/**
 * Add the weights and the bias of a layer to an object.
 *
 * @param struct json *object
 *   The object.
 * @param const struct layer_names *names
 *   The names of the two.
 * @param const struct lstm_layer *layer
 *   The layer.
 */
static void add_layer(struct json *object, const struct layer_names *names, const struct lstm_layer *layer) {
  const struct matrix weights = {.items = layer->weights, .row_count = layer->output_size, .column_count = layer->input_size};
  struct json *rows = matrix_to_json(&weights);
  json_object_add(object, names->weights, rows);
  const struct vector bias = {.items = layer->bias, .count = layer->output_size};
  struct json *numbers = vector_to_json(&bias);
  json_object_add(object, names->bias, numbers);
}

/** {@inheritdoc} */
void lstm_internal_file_add_cell(struct json *object, const struct lstm_cell *cell) {
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    const struct lstm_layer layer = lstm_internal_cell_find_gate(cell, gate);
    add_layer(object, &gate_names[gate], &layer);
  }
}

/** {@inheritdoc} */
void lstm_internal_file_add_output(struct json *object, const struct lstm_layer *output_layer) {
  add_layer(object, &output_names, output_layer);
}

/** {@inheritdoc} */
void lstm_internal_file_list_cell_names(const char **names_out) {
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    names_out[2 * gate] = gate_names[gate].weights;
    names_out[(2 * gate) + 1] = gate_names[gate].bias;
  }
}

/** {@inheritdoc} */
void lstm_internal_file_list_output_names(const char **names_out) {
  names_out[0] = output_names.weights;
  names_out[1] = output_names.bias;
}

/**
 * Check the sizes of some weights in a file.
 *
 * @param const struct lstm_file_part *part
 *   The object with the weights.
 * @param const char *name
 *   Their name.
 * @param size_t row_count
 *   How many rows there have to be.
 * @param size_t column_count
 *   How many numbers each row has to have.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
static enum lstm_status check_sizes(const struct lstm_file_part *part, const char *name, size_t row_count, size_t column_count) {
  struct json_error cause;
  const struct json *rows = NULL;
  if (json_read_array(part->object, name, &rows, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  size_t right_count = 0;
  for (const struct json *row = json_first_child(rows); row != NULL; row = json_next(row)) {
    right_count += (json_count(row) == column_count);
  }
  if (json_count(rows) != row_count || right_count != row_count) {
    return lstm_internal_file_refuse_form(part, name, "the matrix doesn't fit the sizes in the file");
  }
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_check_cell(const struct lstm_file_part *part, const struct lstm_cell_shape *shape) {
  // Where a size_t has 32 bits, the sum can be too large for it. It is SIZE_MAX then, and no row is
  // so long.
  size_t read_size = allocator_size_add(shape->input_size, shape->states_size);

  // The other three layers have as many weights. They are compared when they are read.
  return check_sizes(part, gate_names[LSTM_STEP_FORGET_GATE].weights, shape->states_size, read_size);
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_check_output(const struct lstm_file_part *part, size_t output_size, size_t states_size) {
  return check_sizes(part, output_names.weights, output_size, states_size);
}

/**
 * Read the weights and the bias of a layer.
 *
 * @param const struct lstm_file_part *part
 *   The object with the layer.
 * @param const struct layer_names *names
 *   The names of the two.
 * @param const struct lstm_layer *layer
 *   The layer, whose parameters are written.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_layer(const struct lstm_file_part *part, const struct layer_names *names, const struct lstm_layer *layer) {
  struct json_error cause;
  const struct json *rows = NULL;
  const struct json *numbers = NULL;
  struct matrix weights = {.items = layer->weights, .row_count = layer->output_size, .column_count = layer->input_size};
  struct vector bias = {.items = layer->bias, .count = layer->output_size};
  if (json_read_array(part->object, names->weights, &rows, &cause) != JSON_OK || json_read_array(part->object, names->bias, &numbers, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  if (matrix_read_json(rows, &weights, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_numbers(part, names->weights, &cause);
  }
  if (vector_read_json(numbers, &bias, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_numbers(part, names->bias, &cause);
  }
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_read_cell(const struct lstm_file_part *part, const struct lstm_cell *cell) {
  enum lstm_status status = LSTM_OK;
  for (size_t gate = 0; gate < LSTM_GATE_COUNT && status == LSTM_OK; gate++) {
    const struct lstm_layer layer = lstm_internal_cell_find_gate(cell, gate);
    status = read_layer(part, &gate_names[gate], &layer);
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_read_output(const struct lstm_file_part *part, const struct lstm_layer *output_layer) {
  return read_layer(part, &output_names, output_layer);
}
