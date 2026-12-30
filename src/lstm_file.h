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
 * @file lstm_file.h
 * @brief What the file of a model and the file of an encoder-decoder have in common: named numbers,
 *   and an object that is written or read as a whole.
 */

#ifndef LSTM_FILE_H
#define LSTM_FILE_H

#include <json.h>

/**
 * What the file of an encoder-decoder says about itself, in its member "kind". The file of a model
 * has no such member.
 */
#define LSTM_PAIR_FILE_KIND "encoder-decoder"

/**
 * An object in a file, and where it stands.
 */
struct lstm_file_part {

  /**
   * The object. It belongs to the file.
   *
   * @var const struct json *object.
   */
  const struct json *object;

  /**
   * What a message says before the name of a member: nothing in the file of a model, and "encoder."
   * or "decoder." in the file of an encoder-decoder.
   *
   * @var const char *path.
   */
  const char *path;
};

/**
 * Log what is wrong with a member.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 * @param const char *reason
 *   What is wrong.
 * @param const char *name
 *   The member's name.
 */
void lstm_internal_file_log_member(const struct lstm_file_part *part, const char *reason, const char *name);

/**
 * Read a number.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 * @param const char *name
 *   The number's name.
 * @param double *value_out
 *   Where the number is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
int lstm_internal_file_read_number(const struct lstm_file_part *part, const char *name, double *value_out);

/**
 * Read a whole number that isn't negative and fits into an int.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 * @param const char *name
 *   The number's name.
 * @param int *value_out
 *   Where the number is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
int lstm_internal_file_read_whole_number(const struct lstm_file_part *part, const char *name, int *value_out);

/**
 * Check which format an object has, and log the reason when it is refused.
 *
 * @param const struct lstm_file_part *part
 *   The object.
 * @param int known_format
 *   The only format that this version of the library reads.
 * @param const char *reason
 *   What is logged for another one.
 *
 * @return int
 *   0 when it is the known one; otherwise 1.
 */
int lstm_internal_file_check_format(const struct lstm_file_part *part, int known_format, const char *reason);

/**
 * Tell whether a file holds an encoder-decoder.
 *
 * @param const struct json *file
 *   What is in the file.
 *
 * @return int
 *   1 when the file says that it does; otherwise 0.
 */
int lstm_internal_file_is_pair(const struct json *file);

/**
 * Add a number to an object.
 *
 * @param struct json *object
 *   The object, or NULL when its memory was missing.
 * @param const char *name
 *   The number's name.
 * @param double value
 *   The number.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing or the number isn't finite.
 */
int lstm_internal_file_add_number(struct json *object, const char *name, double value);

/**
 * Write an object into a file, and free the object. An earlier file with this name stays as it was
 * until the new one is complete.
 *
 * @param struct json *object
 *   The object. NULL when it couldn't be made: that is logged here.
 * @param const char *filepath
 *   The path of the file.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
int lstm_internal_file_save(struct json *object, const char *filepath);

/**
 * Read a file.
 *
 * @param const char *filepath
 *   The path of the file.
 *
 * @return struct json*
 *   What is in it, which json_destroy() frees; otherwise NULL, and the reason is logged.
 */
struct json* lstm_internal_file_open(const char *filepath);

#endif // LSTM_FILE_H
