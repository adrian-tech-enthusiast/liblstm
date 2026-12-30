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
 * @file lstm_pair_file.c
 * @brief The file of an encoder-decoder: what it is, and its two models as objects. The README
 *   describes it.
 */

#include <json.h>
#include "lstm_file.h"
#include "lstm_log.h"
#include "lstm_model_file.h"
#include "lstm_model.h"
#include "lstm_pair.h"

/**
 * The format of the files that this version writes and reads. A change that an older version can't
 * read gets the next number. The two models have their own.
 */
#define FILE_FORMAT 1

/**
 * How many members the file has: the kind, the format and the two models.
 */
#define MEMBER_COUNT 4

/** {@inheritdoc} */
int lstm_pair_save(const struct lstm_pair *pair, const char *filepath) {
  if (pair == NULL || filepath == NULL) {
    return lstm_internal_refuse("Saving a pair needs the pair and the path of a file.");
  }

  // A part that is missing counts as a failure when it is added, and so does the object itself.
  struct json *object = json_object();
  struct json *kind = json_string(LSTM_PAIR_FILE_KIND);
  int failure_count = json_object_add(object, "kind", kind);
  failure_count += lstm_internal_file_add_number(object, "format", FILE_FORMAT);
  struct json *encoder = lstm_internal_model_file_create_object(pair->encoder);
  failure_count += json_object_add(object, "encoder", encoder);
  struct json *decoder = lstm_internal_model_file_create_object(pair->decoder);
  failure_count += json_object_add(object, "decoder", decoder);
  if (failure_count != 0) {
    json_destroy(object);
    object = NULL;
  }
  return lstm_internal_file_save(object, filepath);
}

/**
 * Make a pair of the two models of a file.
 *
 * @param const struct lstm_file_part *encoder_part
 *   The encoder's object.
 * @param const struct lstm_file_part *decoder_part
 *   The decoder's object.
 *
 * @return struct lstm_pair*
 *   The pair; otherwise NULL, and the reason is logged.
 */
static struct lstm_pair* read_models(const struct lstm_file_part *encoder_part, const struct lstm_file_part *decoder_part) {
  struct lstm_model *encoder = lstm_internal_model_file_read_object(encoder_part);
  if (encoder == NULL) {
    return NULL;
  }
  struct lstm_model *decoder = lstm_internal_model_file_read_object(decoder_part);
  if (decoder == NULL) {
    lstm_model_destroy(encoder);
    return NULL;
  }

  // A file keeps the rules of lstm_pair_create().
  const struct lstm_model_options encoder_options = lstm_model_get_options(encoder);
  const struct lstm_model_options decoder_options = lstm_model_get_options(decoder);
  if (lstm_internal_pair_check_options(&encoder_options, &decoder_options) != 0) {
    lstm_model_destroy(encoder);
    lstm_model_destroy(decoder);
    return NULL;
  }
  return lstm_internal_pair_join(encoder, decoder);
}

/**
 * Make a pair of what is in a file.
 *
 * @param const struct json *file
 *   What is in the file.
 *
 * @return struct lstm_pair*
 *   The pair; otherwise NULL, and the reason is logged.
 */
static struct lstm_pair* read_pair(const struct json *file) {
  if (!lstm_internal_file_is_pair(file)) {
    lstm_internal_log_refusal("The file doesn't hold an encoder-decoder. If it holds one model, lstm_model_open() opens it.");
    return NULL;
  }
  const struct lstm_file_part part = {.object = file, .path = ""};
  if (lstm_internal_file_check_format(&part, FILE_FORMAT, "The file of a pair has a format that this version of the library doesn't know.") != 0) {
    return NULL;
  }
  const struct lstm_file_part encoder = {.object = json_get_object(file, "encoder"), .path = "encoder."};
  const struct lstm_file_part decoder = {.object = json_get_object(file, "decoder"), .path = "decoder."};
  if (encoder.object == NULL || decoder.object == NULL) {
    lstm_internal_log_refusal("The file of a pair needs two objects with the names encoder and decoder.");
    return NULL;
  }

  // Every name is there. So when there are no more members, none stands twice and none is unknown.
  if (json_count(file) != MEMBER_COUNT) {
    lstm_internal_log_refusal("The file of a pair has a member that this version of the library doesn't know, or one twice.");
    return NULL;
  }
  return read_models(&encoder, &decoder);
}

/** {@inheritdoc} */
struct lstm_pair* lstm_pair_open(const char *filepath) {
  if (filepath == NULL) {
    lstm_internal_log_refusal("Opening a pair needs the path of a file.");
    return NULL;
  }
  struct json *file = lstm_internal_file_open(filepath);
  if (file == NULL) {
    return NULL;
  }
  struct lstm_pair *pair = read_pair(file);
  json_destroy(file);
  return pair;
}
