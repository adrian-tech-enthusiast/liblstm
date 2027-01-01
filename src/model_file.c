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
 * @file model_file.c
 * @brief The file of a model: its options, its weights and its biases, each with a name. The README
 *   describes it.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <json.h>
#include "../include/lstm_model.h"
#include "file.h"
#include "model.h"

/**
 * The format of the file, since the first version of the library.
 */
#define MODEL_FORMAT 1

/**
 * How many members a model has beside its weights and its biases: the format and the six options.
 */
#define OPTION_MEMBERS 7

/**
 * How many members a model has.
 */
#define MODEL_MEMBERS (OPTION_MEMBERS + LSTM_CELL_MEMBERS + LSTM_OUTPUT_MEMBERS)

/** {@inheritdoc} */
enum lstm_status lstm_model_save(const struct lstm_model *model, const char *path, struct lstm_error *error) {
  if (model == NULL || path == NULL) {
    return lstm_internal_file_refuse(error, LSTM_BAD_ARGUMENT, "the model or the path is missing");
  }
  const struct lstm_model_options *options = &model->options;
  struct json *object = json_object();
  json_add_int(object, "format", MODEL_FORMAT);
  json_add_size(object, "input_size", options->input_size);
  json_add_size(object, "states_size", options->states_size);
  json_add_size(object, "output_size", options->output_size);
  json_add_int(object, "output", (int)options->output);
  json_add_double(object, "learning_rate", options->learning_rate);

  // JSON has no infinity, and no limit is a 0 in the file.
  double gradient_limit = isfinite(options->gradient_limit) ? options->gradient_limit : 0.0;
  json_add_double(object, "gradient_limit", gradient_limit);
  lstm_internal_file_add_cell(object, model->cell);
  const struct lstm_layer output_layer = lstm_internal_model_find_output(model);
  lstm_internal_file_add_output(object, &output_layer);
  return lstm_internal_file_save(object, path, error);
}

/**
 * Check the format of a model's object, and that it has only the members of a model.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
static enum lstm_status check_members(const struct lstm_file_part *part) {
  struct json_error cause;
  int format = 0;
  if (json_read_int(part->object, "format", 1, INT_MAX, &format, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  if (format != MODEL_FORMAT) {
    return lstm_internal_file_refuse_form(part, "", "the model in the file has a format that this version of the library doesn't know");
  }
  const char *names[MODEL_MEMBERS] = {"format", "input_size", "states_size", "output_size", "output", "learning_rate", "gradient_limit"};
  lstm_internal_file_list_cell_names(&names[OPTION_MEMBERS]);
  lstm_internal_file_list_output_names(&names[OPTION_MEMBERS + LSTM_CELL_MEMBERS]);
  if (json_check_members(part->object, names, NULL, MODEL_MEMBERS, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  return LSTM_OK;
}

/**
 * Read the options of a model.
 *
 * @param const struct lstm_file_part *part
 *   The object of the model.
 * @param struct lstm_model_options *options_out
 *   Receives the options.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
static enum lstm_status read_options(const struct lstm_file_part *part, struct lstm_model_options *options_out) {
  static const char *const size_names[] = {"input_size", "states_size", "output_size"};
  size_t *const places[] = {&options_out->input_size, &options_out->states_size, &options_out->output_size};
  struct json_error cause;
  enum json_status status = JSON_OK;
  for (size_t i = 0; i < 3 && status == JSON_OK; i++) {
    status = json_read_size(part->object, size_names[i], 1, SIZE_MAX, places[i], &cause);
  }
  int output = 0;
  if (status == JSON_OK) {
    status = json_read_int(part->object, "output", (int)LSTM_OUTPUT_NUMBER, (int)LSTM_OUTPUT_CLASS, &output, &cause);
  }
  if (status == JSON_OK) {
    status = json_read_double(part->object, "learning_rate", 0.0, DBL_MAX, &options_out->learning_rate, &cause);
  }
  if (status == JSON_OK) {
    status = json_read_double(part->object, "gradient_limit", 0.0, DBL_MAX, &options_out->gradient_limit, &cause);
  }
  if (status != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  options_out->output = (enum lstm_output)output;
  options_out->gradient_limit = (options_out->gradient_limit == 0.0) ? PARAMETER_NO_LIMIT : options_out->gradient_limit;
  return LSTM_OK;
}

/**
 * Create a model with the options of a file, and read its weights and its biases.
 *
 * @param const struct lstm_file_part *part
 *   The object of the model.
 * @param const struct lstm_model_options *options
 *   The options.
 * @param struct lstm_model **model_out
 *   Receives the model, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_weights(const struct lstm_file_part *part, const struct lstm_model_options *options, struct lstm_model **model_out) {
  enum lstm_status status = lstm_internal_model_create_zeros(options, model_out);
  if (status != LSTM_OK) {
    return lstm_internal_file_refuse(part->error, status, "there is no memory for the model in the file");
  }
  status = lstm_internal_file_read_cell(part, (*model_out)->cell);
  if (status == LSTM_OK) {
    const struct lstm_layer output_layer = lstm_internal_model_find_output(*model_out);
    status = lstm_internal_file_read_output(part, &output_layer);
  }
  if (status != LSTM_OK) {
    lstm_model_destroy(model_out);
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_read_model(const struct lstm_file_part *part, struct lstm_model **model_out) {
  struct lstm_model_options options = {.input_size = 0};
  enum lstm_status status = check_members(part);
  if (status == LSTM_OK) {
    status = read_options(part, &options);
  }
  const struct lstm_cell_shape shape = {.input_size = options.input_size, .states_size = options.states_size};
  if (status == LSTM_OK) {
    status = lstm_internal_file_check_cell(part, &shape);
  }
  if (status == LSTM_OK) {
    status = lstm_internal_file_check_output(part, options.output_size, options.states_size);
  }
  return (status == LSTM_OK) ? read_weights(part, &options, model_out) : status;
}

/** {@inheritdoc} */
enum lstm_status lstm_model_open(const char *path, size_t max_length, struct lstm_model **model_out, struct lstm_error *error) {
  if (model_out == NULL) {
    return lstm_internal_file_refuse(error, LSTM_BAD_ARGUMENT, "the place for the model is missing");
  }
  *model_out = NULL;
  struct json *tree = NULL;
  enum lstm_status status = lstm_internal_file_open(path, max_length, &tree, error);
  if (status != LSTM_OK) {
    return status;
  }
  const struct lstm_file_part part = {.object = tree, .prefix = "", .error = error};
  if (lstm_internal_file_has_pair(tree)) {
    status = lstm_internal_file_refuse(error, LSTM_WRONG_FORM, "the file holds a pair, which lstm_pair_open() opens, and not one model");
  } else {
    status = lstm_internal_file_read_model(&part, model_out);
  }
  json_destroy(&tree);
  return status;
}
