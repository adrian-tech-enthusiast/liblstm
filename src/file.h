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
 * @file file.h
 * @brief What the file of a model and that of a pair have in common: how they are opened, saved and
 *   refused, and how the weights stand in them.
 */

#ifndef FILE_H
#define FILE_H

#include <stdbool.h>
#include <stddef.h>
#include <json.h>
#include "../include/lstm_status_codes.h"
#include "cell.h"
#include "layer.h"
#include "model.h"

/**
 * The value of the member "kind" in the file of a pair. The file of a model has no such member.
 */
#define LSTM_PAIR_KIND "encoder-decoder"

/**
 * How many members a cell has in a file: the weights and the bias of each layer.
 */
#define LSTM_CELL_MEMBERS (2 * LSTM_GATE_COUNT)

/**
 * How many members an output has in a file: its weights and its bias.
 */
#define LSTM_OUTPUT_MEMBERS 2

/**
 * An object of a file that is being read.
 */
struct lstm_file_part {

  /**
   * The object.
   *
   * @var const struct json *object.
   */
  const struct json *object;

  /**
   * What stands in front of each reason: "encoder: ", or an empty text for the file itself.
   *
   * @var const char *prefix.
   */
  const char *prefix;

  /**
   * Receives the reason of a refusal, or NULL.
   *
   * @var struct lstm_error *error.
   */
  struct lstm_error *error;
};

/**
 * Write the reason of a refusal, when somebody wants to know it.
 *
 * @param struct lstm_error *error
 *   Receives the reason, or NULL.
 * @param enum lstm_status status
 *   The status of the call.
 * @param const char *reason
 *   The reason.
 *
 * @return enum lstm_status
 *   The same status, for a return.
 */
enum lstm_status lstm_internal_file_refuse(struct lstm_error *error, enum lstm_status status, const char *reason);

/**
 * Write why a part of a file has a wrong form.
 *
 * @param const struct lstm_file_part *part
 *   The part.
 * @param const char *name
 *   The name of the member that the reason is about, or an empty text for the part as a whole.
 * @param const char *reason
 *   The reason.
 *
 * @return enum lstm_status
 *   LSTM_WRONG_FORM, for a return.
 */
enum lstm_status lstm_internal_file_refuse_form(const struct lstm_file_part *part, const char *name, const char *reason);

/**
 * Write the reason of libjson for the numbers in a member, such as "w_f: row 1: element 2 is no
 * finite number".
 *
 * @param const struct lstm_file_part *part
 *   The part with the member.
 * @param const char *name
 *   The name of the member, which the reason doesn't have.
 * @param const struct json_error *cause
 *   What libjson says.
 *
 * @return enum lstm_status
 *   LSTM_WRONG_FORM, or LSTM_NO_MEMORY when that is the cause.
 */
enum lstm_status lstm_internal_file_refuse_numbers(const struct lstm_file_part *part, const char *name, const struct json_error *cause);

/**
 * Write the reason of libjson for a member of a part, when the reason names it already.
 *
 * @param const struct lstm_file_part *part
 *   The part.
 * @param const struct json_error *cause
 *   What libjson says.
 *
 * @return enum lstm_status
 *   LSTM_WRONG_FORM, or LSTM_NO_MEMORY when that is the cause.
 */
enum lstm_status lstm_internal_file_refuse_member(const struct lstm_file_part *part, const struct json_error *cause);

/**
 * Read a file into a tree.
 *
 * @param const char *path
 *   The path, or NULL.
 * @param size_t max_length
 *   The largest number of bytes.
 * @param struct json **tree_out
 *   Receives the tree, which json_destroy() frees, or NULL after a refusal.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal, or NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NO_MEMORY, LSTM_TOO_LARGE, LSTM_WRONG_FORM, or
 *   LSTM_READ_FAILED.
 */
enum lstm_status lstm_internal_file_open(const char *path, size_t max_length, struct json **tree_out, struct lstm_error *error);

/**
 * Write a tree into a file, and free it.
 *
 * @param struct json *tree
 *   The tree, or NULL when its memory was missing.
 * @param const char *path
 *   The path.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal, or NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_NO_MEMORY, LSTM_RESULT_NOT_FINITE, or LSTM_WRITE_FAILED.
 */
enum lstm_status lstm_internal_file_save(struct json *tree, const char *path, struct lstm_error *error);

/**
 * Tell whether a tree is that of a pair.
 *
 * @param const struct json *tree
 *   The tree.
 *
 * @return bool
 *   True when its member "kind" says so.
 */
bool lstm_internal_file_has_pair(const struct json *tree);

/**
 * Add the weights and the biases of a cell to an object.
 *
 * @param struct json *object
 *   The object, which remembers when something can't be added.
 * @param const struct lstm_cell *cell
 *   The cell.
 */
void lstm_internal_file_add_cell(struct json *object, const struct lstm_cell *cell);

/**
 * Add the weights and the bias of an output to an object.
 *
 * @param struct json *object
 *   The object, which remembers when something can't be added.
 * @param const struct lstm_layer *output_layer
 *   The layer of the output.
 */
void lstm_internal_file_add_output(struct json *object, const struct lstm_layer *output_layer);

/**
 * List the names that the members of a cell have.
 *
 * @param const char **names_out
 *   Receives LSTM_CELL_MEMBERS names.
 */
void lstm_internal_file_list_cell_names(const char **names_out);

/**
 * List the names that the members of an output have.
 *
 * @param const char **names_out
 *   Receives LSTM_OUTPUT_MEMBERS names.
 */
void lstm_internal_file_list_output_names(const char **names_out);

/**
 * Check that the weights of a cell in a file have the sizes that the file says. So a file with
 * wrong sizes takes no more memory than its own numbers need.
 *
 * @param const struct lstm_file_part *part
 *   The object with the cell.
 * @param const struct lstm_cell_shape *shape
 *   The sizes.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
enum lstm_status lstm_internal_file_check_cell(const struct lstm_file_part *part, const struct lstm_cell_shape *shape);

/**
 * Check that the weights of an output in a file have the sizes that the file says.
 *
 * @param const struct lstm_file_part *part
 *   The object with the output.
 * @param size_t output_size
 *   How many numbers the output has.
 * @param size_t states_size
 *   How many numbers it reads.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_WRONG_FORM.
 */
enum lstm_status lstm_internal_file_check_output(const struct lstm_file_part *part, size_t output_size, size_t states_size);

/**
 * Read the weights and the biases of a cell.
 *
 * @param const struct lstm_file_part *part
 *   The object with the cell.
 * @param const struct lstm_cell *cell
 *   The cell, whose parameters are written.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_file_read_cell(const struct lstm_file_part *part, const struct lstm_cell *cell);

/**
 * Read the weights and the bias of an output.
 *
 * @param const struct lstm_file_part *part
 *   The object with the output.
 * @param const struct lstm_layer *output_layer
 *   The layer, whose parameters are written.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_file_read_output(const struct lstm_file_part *part, const struct lstm_layer *output_layer);

/**
 * Make a model of an object with the members of a model's file.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 * @param struct lstm_model **model_out
 *   Receives the model, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_WRONG_FORM, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_file_read_model(const struct lstm_file_part *part, struct lstm_model **model_out);

#endif // FILE_H
