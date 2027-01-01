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
 * @file pair_file.c
 * @brief The file of a pair: its options, and the weights and biases of its two halves. The README
 *   describes it.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <json.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_model.h"
#include "../include/lstm_pair.h"
#include "file.h"
#include "pair.h"

/**
 * The format of the file. It has one number for each option.
 */
#define PAIR_FORMAT 2

/**
 * The format of earlier versions. Its two halves are whole models, and the output of the first one
 * was never read.
 */
#define OLD_PAIR_FORMAT 1

/** {@inheritdoc} */
enum lstm_status lstm_pair_save(const struct lstm_pair *pair, const char *path, struct lstm_error *error) {
  if (pair == NULL || path == NULL) {
    return lstm_internal_file_refuse(error, LSTM_BAD_ARGUMENT, "the pair or the path is missing");
  }
  const struct lstm_pair_options options = lstm_pair_options(pair);
  struct json *object = json_object();
  json_add_text(object, "kind", LSTM_PAIR_KIND);
  json_add_int(object, "format", PAIR_FORMAT);
  json_add_size(object, "input_size", options.input_size);
  json_add_size(object, "states_size", options.states_size);
  json_add_size(object, "class_count", options.class_count);
  json_add_double(object, "encoder_learning_rate", options.learning_rates.encoder);
  json_add_double(object, "decoder_learning_rate", options.learning_rates.decoder);

  // JSON has no infinity, and no limit is a 0 in the file.
  double gradient_limit = isfinite(options.gradient_limit) ? options.gradient_limit : 0.0;
  json_add_double(object, "gradient_limit", gradient_limit);
  struct json *encoder = json_add_object(object, "encoder");
  lstm_internal_file_add_cell(encoder, pair->encoder);
  struct json *decoder = json_add_object(object, "decoder");
  lstm_internal_file_add_cell(decoder, pair->decoder->cell);
  const struct lstm_layer output_layer = lstm_internal_model_find_output(pair->decoder);
  lstm_internal_file_add_output(decoder, &output_layer);
  return lstm_internal_file_save(object, path, error);
}

/**
 * Find the two halves of a pair in its file, and check that it has only known members.
 *
 * @param const struct lstm_file_part *part
 *   The file.
 * @param const char *const *names
 *   The names of its members.
 * @param size_t name_count
 *   How many names there are.
 * @param struct lstm_file_part *encoder_out
 *   Receives the object of the encoder.
 * @param struct lstm_file_part *decoder_out
 *   Receives the object of the decoder.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
static enum lstm_status find_halves(const struct lstm_file_part *part, const char *const *names, size_t name_count, struct lstm_file_part *encoder_out, struct lstm_file_part *decoder_out) {
  struct json_error cause;
  *encoder_out = (struct lstm_file_part){.object = NULL, .prefix = "encoder: ", .error = part->error};
  *decoder_out = (struct lstm_file_part){.object = NULL, .prefix = "decoder: ", .error = part->error};
  enum json_status status = json_check_members(part->object, names, NULL, name_count, &cause);
  if (status == JSON_OK) {
    status = json_read_object(part->object, "encoder", &encoder_out->object, &cause);
  }
  if (status == JSON_OK) {
    status = json_read_object(part->object, "decoder", &decoder_out->object, &cause);
  }
  return (status == JSON_OK) ? LSTM_OK : lstm_internal_file_refuse_member(part, &cause);
}

/**
 * Read the options of a pair.
 *
 * @param const struct lstm_file_part *part
 *   The file.
 * @param struct lstm_pair_options *options_out
 *   Receives the options.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
static enum lstm_status read_options(const struct lstm_file_part *part, struct lstm_pair_options *options_out) {
  static const char *const size_names[] = {"input_size", "states_size", "class_count"};
  static const char *const number_names[] = {"encoder_learning_rate", "decoder_learning_rate", "gradient_limit"};
  size_t *const sizes[] = {&options_out->input_size, &options_out->states_size, &options_out->class_count};
  double *const numbers[] = {&options_out->learning_rates.encoder, &options_out->learning_rates.decoder, &options_out->gradient_limit};
  struct json_error cause;
  enum json_status status = JSON_OK;
  for (size_t i = 0; i < 3 && status == JSON_OK; i++) {
    status = json_read_size(part->object, size_names[i], 1, SIZE_MAX, sizes[i], &cause);
  }
  for (size_t i = 0; i < 3 && status == JSON_OK; i++) {
    status = json_read_double(part->object, number_names[i], 0.0, DBL_MAX, numbers[i], &cause);
  }
  if (status != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  options_out->gradient_limit = (options_out->gradient_limit == 0.0) ? PARAMETER_NO_LIMIT : options_out->gradient_limit;
  return LSTM_OK;
}

/**
 * Check the members of one half of a pair, and the sizes of its weights.
 *
 * @param const struct lstm_file_part *half
 *   The object of the half.
 * @param const struct lstm_cell_shape *shape
 *   The sizes of its cell.
 * @param size_t class_count
 *   How many classes its output has, or 0 for a half without an output.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
static enum lstm_status check_half(const struct lstm_file_part *half, const struct lstm_cell_shape *shape, size_t class_count) {
  const char *names[LSTM_CELL_MEMBERS + LSTM_OUTPUT_MEMBERS];
  lstm_internal_file_list_cell_names(names);
  lstm_internal_file_list_output_names(&names[LSTM_CELL_MEMBERS]);
  size_t name_count = LSTM_CELL_MEMBERS + ((class_count == 0) ? 0 : LSTM_OUTPUT_MEMBERS);
  struct json_error cause;
  if (json_check_members(half->object, names, NULL, name_count, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_member(half, &cause);
  }
  enum lstm_status status = lstm_internal_file_check_cell(half, shape);
  return (status == LSTM_OK && class_count != 0) ? lstm_internal_file_check_output(half, class_count, shape->states_size) : status;
}

/**
 * Create a pair with the options of a file, and read its weights and its biases.
 *
 * @param const struct lstm_file_part *encoder
 *   The object of the encoder, which is checked.
 * @param const struct lstm_file_part *decoder
 *   The object of the decoder, which is checked.
 * @param const struct lstm_pair_options *options
 *   The options.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_weights(const struct lstm_file_part *encoder, const struct lstm_file_part *decoder, const struct lstm_pair_options *options, struct lstm_pair **pair_out) {
  enum lstm_status status = lstm_internal_pair_create_zeros(options, pair_out);
  if (status != LSTM_OK) {
    return lstm_internal_file_refuse(encoder->error, status, "there is no memory for the pair in the file");
  }
  status = lstm_internal_file_read_cell(encoder, (*pair_out)->encoder);
  if (status == LSTM_OK) {
    status = lstm_internal_file_read_cell(decoder, (*pair_out)->decoder->cell);
  }
  if (status == LSTM_OK) {
    const struct lstm_layer output_layer = lstm_internal_model_find_output((*pair_out)->decoder);
    status = lstm_internal_file_read_output(decoder, &output_layer);
  }
  if (status != LSTM_OK) {
    lstm_pair_destroy(pair_out);
  }
  return status;
}

/**
 * Make a pair of a file with the format of today.
 *
 * @param const struct lstm_file_part *part
 *   The file.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_pair(const struct lstm_file_part *part, struct lstm_pair **pair_out) {
  static const char *const names[] = {"kind", "format", "input_size", "states_size", "class_count", "encoder_learning_rate", "decoder_learning_rate", "gradient_limit", "encoder", "decoder"};
  struct lstm_file_part encoder;
  struct lstm_file_part decoder;
  struct lstm_pair_options options = {.input_size = 0};
  enum lstm_status status = find_halves(part, names, sizeof(names) / sizeof(names[0]), &encoder, &decoder);
  if (status == LSTM_OK) {
    status = read_options(part, &options);
  }
  const struct lstm_cell_shape encoder_shape = {.input_size = options.input_size, .states_size = options.states_size};
  const struct lstm_cell_shape decoder_shape = {.input_size = options.class_count, .states_size = options.states_size};
  if (status == LSTM_OK) {
    status = check_half(&encoder, &encoder_shape, 0);
  }
  if (status == LSTM_OK) {
    status = check_half(&decoder, &decoder_shape, options.class_count);
  }
  return (status == LSTM_OK) ? read_weights(&encoder, &decoder, &options, pair_out) : status;
}

/**
 * Make a pair of the two models of an old file, when they fit each other.
 *
 * @param const struct lstm_file_part *part
 *   The file.
 * @param struct lstm_model *encoder
 *   The model that reads a question. It changes its cell with the pair, and its output isn't used.
 * @param struct lstm_model **decoder
 *   The model that writes an answer. It goes into the pair, and NULL stays behind.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status join_models(const struct lstm_file_part *part, struct lstm_model *encoder, struct lstm_model **decoder, struct lstm_pair **pair_out) {
  const struct lstm_model_options *reads = &encoder->options;
  const struct lstm_model_options *writes = &(*decoder)->options;
  bool has_classes = (writes->output == LSTM_OUTPUT_CLASS && writes->input_size == writes->output_size);
  if (!has_classes || reads->states_size != writes->states_size || reads->gradient_limit != writes->gradient_limit) {
    return lstm_internal_file_refuse_form(part, "", "the two models in the file don't fit each other");
  }
  const struct lstm_pair_options options = {
    .input_size = reads->input_size,
    .states_size = reads->states_size,
    .class_count = writes->output_size,
    .learning_rates = {.encoder = reads->learning_rate, .decoder = writes->learning_rate},
    .gradient_limit = writes->gradient_limit,
  };
  enum lstm_status status = lstm_internal_pair_create_zeros(&options, pair_out);
  if (status != LSTM_OK) {
    return lstm_internal_file_refuse(part->error, status, "there is no memory for the pair in the file");
  }
  struct lstm_cell *empty_cell = (*pair_out)->encoder;
  (*pair_out)->encoder = encoder->cell;
  encoder->cell = empty_cell;
  lstm_model_destroy(&(*pair_out)->decoder);
  (*pair_out)->decoder = *decoder;
  *decoder = NULL;
  return LSTM_OK;
}

/**
 * Make a pair of a file with the format of earlier versions.
 *
 * @param const struct lstm_file_part *part
 *   The file.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_old_pair(const struct lstm_file_part *part, struct lstm_pair **pair_out) {
  static const char *const names[] = {"kind", "format", "encoder", "decoder"};
  struct lstm_file_part encoder_part;
  struct lstm_file_part decoder_part;
  struct lstm_model *encoder = NULL;
  struct lstm_model *decoder = NULL;
  enum lstm_status status = find_halves(part, names, sizeof(names) / sizeof(names[0]), &encoder_part, &decoder_part);
  if (status == LSTM_OK) {
    status = lstm_internal_file_read_model(&encoder_part, &encoder);
  }
  if (status == LSTM_OK) {
    status = lstm_internal_file_read_model(&decoder_part, &decoder);
  }
  if (status == LSTM_OK) {
    status = join_models(part, encoder, &decoder, pair_out);
  }
  lstm_model_destroy(&encoder);
  lstm_model_destroy(&decoder);
  return status;
}

/**
 * Make a pair of a file, whichever format it has.
 *
 * @param const struct lstm_file_part *part
 *   The file.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_any_pair(const struct lstm_file_part *part, struct lstm_pair **pair_out) {
  if (!lstm_internal_file_has_pair(part->object)) {
    return lstm_internal_file_refuse_form(part, "", "the file holds no pair");
  }
  struct json_error cause;
  int format = 0;
  if (json_read_int(part->object, "format", 1, INT_MAX, &format, &cause) != JSON_OK) {
    return lstm_internal_file_refuse_member(part, &cause);
  }
  if (format == OLD_PAIR_FORMAT) {
    return read_old_pair(part, pair_out);
  }
  if (format == PAIR_FORMAT) {
    return read_pair(part, pair_out);
  }
  return lstm_internal_file_refuse_form(part, "", "the pair in the file has a format that this version of the library doesn't know");
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_open(const char *path, size_t max_length, struct lstm_pair **pair_out, struct lstm_error *error) {
  if (pair_out == NULL) {
    return lstm_internal_file_refuse(error, LSTM_BAD_ARGUMENT, "the place for the pair is missing");
  }
  *pair_out = NULL;
  struct json *tree = NULL;
  enum lstm_status status = lstm_internal_file_open(path, max_length, &tree, error);
  if (status != LSTM_OK) {
    return status;
  }
  const struct lstm_file_part part = {.object = tree, .prefix = "", .error = error};
  status = read_any_pair(&part, pair_out);
  json_destroy(&tree);
  return status;
}
