/**
 * @file lstm_file.c
 * @brief The JSON behind both files. It reads single members and says which one is wrong, and it writes a
 *   file so that an earlier one stays until the new one is complete.
 */

#include <stdio.h>
#include <string.h>
#include <allocator.h>
#include <filehelper.h>
#include <json.h>
#include "lstm_file.h"
#include "lstm_log.h"

/**
 * Room for a reason of libjson or of the system. A path in it that is too long loses its end.
 */
#define REASON_SIZE 400

/**
 * Room for the name of a member, with the object that it stands in.
 */
#define MEMBER_NAME_SIZE 64

/** {@inheritdoc} */
void lstm_internal_file_log_member(const struct lstm_file_part *part, const char *reason, const char *name) {
  char member[MEMBER_NAME_SIZE];

  // Every name fits, with the object before it.
  (void)snprintf(member, sizeof(member), "%s%s", part->path, name);
  lstm_internal_log_detail(reason, member);
}

/** {@inheritdoc} */
int lstm_internal_file_read_number(const struct lstm_file_part *part, const char *name, double *value_out) {
  const struct json *node = json_find_node(part->object, name, '\0');
  if (json_node_to_double(node, value_out) != 0) {
    lstm_internal_file_log_member(part, "The file of a model needs a number with this name", name);
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_file_read_whole_number(const struct lstm_file_part *part, const char *name, int *value_out) {
  const struct json *node = json_find_node(part->object, name, '\0');
  int value = 0;
  if (json_node_to_int(node, &value) != 0 || value < 0) {
    lstm_internal_file_log_member(part, "The file of a model needs a whole number with this name", name);
    return 1;
  }
  *value_out = value;
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_file_check_format(const struct lstm_file_part *part, int known_format, const char *reason) {
  int format = 0;
  if (lstm_internal_file_read_whole_number(part, "format", &format) != 0) {
    return 1;
  }
  return (format == known_format) ? 0 : lstm_internal_refuse(reason);
}

/** {@inheritdoc} */
int lstm_internal_file_is_pair(const struct json *file) {
  const struct json *node = json_find_node(file, "kind", '\0');
  const char *kind = json_node_to_text(node);
  return kind != NULL && strcmp(kind, LSTM_PAIR_FILE_KIND) == 0;
}

/** {@inheritdoc} */
int lstm_internal_file_add_number(struct json *object, const char *name, double value) {
  // json_object_add() refuses a number that couldn't be made.
  struct json *number = json_number(value);
  return json_object_add(object, name, number);
}

/** {@inheritdoc} */
int lstm_internal_file_save(struct json *object, const char *filepath) {
  char *text = json_encode(object);
  json_destroy(object);
  if (text == NULL) {
    return lstm_internal_refuse("A model can't be written: the memory is missing, or one of its numbers isn't finite.");
  }

  // An earlier file stays as it was until the new one is complete.
  int status = file_replace_contents(filepath, text, FILE_SYNCED);
  if (status != 0) {
    char reason[REASON_SIZE];
    (void)file_error_text(filepath, reason, sizeof(reason)); // It fails only when a path loses its end.
    lstm_internal_log_detail("The file of a model can't be written", reason);
  }
  allocator_free(text);
  return status;
}

/** {@inheritdoc} */
struct json* lstm_internal_file_open(const char *filepath) {
  struct json_error error;
  struct json *file = json_open_with_error(filepath, &error);
  if (file == NULL) {
    char reason[REASON_SIZE];
    (void)json_error_text(&error, reason, sizeof(reason)); // JSON_ERROR_TEXT_SIZE bytes are enough.
    lstm_internal_log_detail("The file of a model can't be read", reason);
  }
  return file;
}
