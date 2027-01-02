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
 * @file file.c
 * @brief The JSON behind both kinds of file: it opens and saves a tree, and says why a file is
 *   refused.
 */

#include <stdbool.h>
#include <string.h>
#include <json.h>
#include <str_copy.h>
#include <str_rule_exceptions.h>
#include "file.h"

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_refuse(struct lstm_error *error, enum lstm_status status, const char *reason) {
  if (error != NULL) {
    *error = (struct lstm_error){.status = status};
    str_copy_text_into(reason, error->reason, sizeof(error->reason));
  }
  return status;
}

/**
 * Write a reason behind the part of the file and the member that it is about.
 *
 * @param const struct lstm_file_part *part
 *   The part, whose error isn't NULL.
 * @param const char *name
 *   The member, or an empty text when the reason names it itself.
 * @param const char *reason
 *   The reason.
 */
static void write_reason(const struct lstm_file_part *part, const char *name, const char *reason) {
  const char *separator = (name[0] == '\0') ? "" : ": ";
  str_format_text(part->error->reason, sizeof(part->error->reason), "%s%s%s%s", part->prefix, name, separator, reason); // The longest reason of libjson fits behind the longest prefix and name.
}

/**
 * Write what libjson says.
 *
 * @param const struct lstm_file_part *part
 *   The part of the file.
 * @param enum lstm_status status
 *   The status of the call.
 * @param const char *name
 *   The member that it is about, or an empty text.
 * @param const struct json_error *cause
 *   What libjson says.
 *
 * @return enum lstm_status
 *   The same status, for a return.
 */
static enum lstm_status hand_over(const struct lstm_file_part *part, enum lstm_status status, const char *name, const struct json_error *cause) {
  if (part->error != NULL) {
    *part->error = (struct lstm_error){.status = status, .line = cause->line, .column = cause->column, .system_error = cause->system_error};
    write_reason(part, name, cause->reason);
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_refuse_form(const struct lstm_file_part *part, const char *name, const char *reason) {
  if (part->error != NULL) {
    *part->error = (struct lstm_error){.status = LSTM_WRONG_FORM};
    write_reason(part, name, reason);
  }
  return LSTM_WRONG_FORM;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_refuse_numbers(const struct lstm_file_part *part, const char *name, const struct json_error *cause) {
  enum lstm_status status = (cause->status == JSON_NO_MEMORY) ? LSTM_NO_MEMORY : LSTM_WRONG_FORM;
  return hand_over(part, status, name, cause);
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_refuse_member(const struct lstm_file_part *part, const struct json_error *cause) {
  return lstm_internal_file_refuse_numbers(part, "", cause);
}

/**
 * Give the status for a file that libjson refused to read or to write. A file that is written, and
 * whose name only isn't on the disk, isn't refused: lstm_internal_file_save() has its status.
 *
 * @param const struct json_error *cause
 *   What libjson says.
 *
 * @return enum lstm_status
 *   The status.
 */
static enum lstm_status find_status(const struct json_error *cause) {
  switch (cause->status) {
    case JSON_BAD_ARGUMENT:
      return LSTM_BAD_ARGUMENT;
    case JSON_NO_MEMORY:
      return LSTM_NO_MEMORY;
    case JSON_NOT_FINITE:
      return LSTM_RESULT_NOT_FINITE;
    case JSON_TOO_LARGE:
      // With a place in the text, it is a number that no double can hold, or brackets that lie too
      // deep inside each other. No limit of the program lets such a file in.
      return (cause->line == 0) ? LSTM_TOO_LARGE : LSTM_WRONG_FORM;
    case JSON_READ_FAILED:
      return LSTM_READ_FAILED;
    case JSON_WRITE_FAILED:
      return LSTM_WRITE_FAILED;
    case JSON_OK:
    case JSON_WRONG_FORM:
    case JSON_WRONG_TYPE:
    case JSON_NOT_WHOLE:
    case JSON_TOO_SMALL:
    case JSON_MEMBER_MISSING:
    case JSON_MEMBER_UNKNOWN:
    case JSON_MEMBER_TWICE:
    case JSON_NAME_NOT_SYNCED:
    default:
      return LSTM_WRONG_FORM;
  }
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_open(const char *path, size_t max_length, struct json **tree_out, struct lstm_error *error) {
  struct json_error cause;
  *tree_out = json_open(path, max_length, &cause);
  if (*tree_out != NULL) {
    return LSTM_OK;
  }
  const struct lstm_file_part whole_file = {.object = NULL, .prefix = "", .error = error};
  enum lstm_status status = find_status(&cause);
  return hand_over(&whole_file, status, "", &cause);
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_file_save(struct json *tree, const char *path, struct lstm_error *error) {
  if (tree == NULL) {
    return lstm_internal_file_refuse(error, LSTM_NO_MEMORY, "there is not enough memory");
  }
  struct json_error cause;
  enum json_status json_status = json_save(tree, path, &cause);
  json_destroy(&tree);
  if (json_status == JSON_OK) {
    return LSTM_OK;
  }
  const struct lstm_file_part whole_file = {.object = NULL, .prefix = "", .error = error};
  enum lstm_status status = (json_status == JSON_NAME_NOT_SYNCED) ? LSTM_NAME_NOT_SYNCED : find_status(&cause);
  return hand_over(&whole_file, status, "", &cause);
}

/** {@inheritdoc} */
bool lstm_internal_file_has_pair(const struct json *tree) {
  const struct json *node = json_find(tree, "kind");
  const char *kind = json_node_to_text(node);
  return kind != NULL && strcmp(kind, LSTM_PAIR_KIND) == 0;
}
