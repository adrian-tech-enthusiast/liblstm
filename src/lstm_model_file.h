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
 * @file lstm_model_file.h
 * @brief A model as an object of a file. The file of an encoder-decoder has two of them.
 */

#ifndef LSTM_MODEL_FILE_H
#define LSTM_MODEL_FILE_H

#include "../include/lstm.h"
#include "lstm_file.h"

/**
 * Make an object of a model, as the README describes it.
 *
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return struct json*
 *   The object, which json_destroy() frees; otherwise NULL, when the memory is missing or a number
 *   isn't finite.
 */
struct json* lstm_internal_model_file_create_object(const struct lstm_model *model);

/**
 * Make a model of its object.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 *
 * @return struct lstm_model*
 *   The model; otherwise NULL, and the reason is logged.
 */
struct lstm_model* lstm_internal_model_file_read_object(const struct lstm_file_part *part);

#endif // LSTM_MODEL_FILE_H
