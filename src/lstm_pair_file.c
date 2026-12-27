#include <string.h>
#include <json.h>
#include "../include/lstm.h"
#include "lstm_file.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_model_file.h"
#include "lstm_pair.h"
#include "lstm_pair_file.h"

/**
 * What the file of an encoder-decoder says about itself.
 */
#define FILE_KIND "encoder-decoder"

/**
 * The format of the files that this version writes and reads. A change that an older version can't read
 * gets the next number. The two models have their own.
 */
#define FILE_FORMAT 1

/**
 * How many members the file has: the kind, the format and the two models.
 */
#define MEMBER_COUNT 4

/** {@inheritdoc} */
int lstm_internal_file_is_pair(struct json *file) {
  const struct json *kind = json_find_node(file, "kind", '.');
  if (kind == NULL || kind->type != JSON_STRING) {
    return 0;
  }
  return (strcmp(kind->value, FILE_KIND) == 0) ? 1 : 0;
}

/**
 * Make a member of a model.
 *
 * @param const char *name
 *   The member's name.
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return struct json*
 *   The member; otherwise NULL, when the memory is missing or a number isn't finite.
 */
static struct json *create_model_member(const char *name, const struct lstm_model *model) {
  struct json *object = lstm_internal_model_file_create_object(model);
  if (object == NULL) {
    return NULL;
  }
  struct json *member = json_object(name, object);
  if (member == NULL) {
    json_destroy(object);
  }
  return member;
}

/** {@inheritdoc} */
int lstm_pair_save(const struct lstm_pair *pair, const char *filepath) {
  if (pair == NULL || filepath == NULL) {
    lstm_internal_log_refusal("Saving a pair needs the pair and the path of a file.");
    return 1;
  }
  struct json *members[MEMBER_COUNT] = {
    json_object_string("kind", FILE_KIND),
    json_object_number("format", FILE_FORMAT),
    create_model_member("encoder", pair->encoder),
    create_model_member("decoder", pair->decoder),
  };
  struct json *object = lstm_internal_file_create_object(members, MEMBER_COUNT);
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
static struct lstm_pair *read_models(const struct lstm_file_part *encoder_part, const struct lstm_file_part *decoder_part) {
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
  const struct lstm_model_options encoder_options = lstm_internal_model_get_options(encoder);
  const struct lstm_model_options decoder_options = lstm_internal_model_get_options(decoder);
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
 * @param struct json *file
 *   What is in the file.
 *
 * @return struct lstm_pair*
 *   The pair; otherwise NULL, and the reason is logged.
 */
static struct lstm_pair *read_pair(struct json *file) {
  if (lstm_internal_file_is_pair(file) == 0) {
    lstm_internal_log_refusal("The file doesn't hold an encoder-decoder. If it holds one model, lstm_model_open() opens it.");
    return NULL;
  }
  const struct lstm_file_part part = {.object = file, .path = ""};
  int format = 0;
  if (lstm_internal_file_read_whole_number(&part, "format", &format) != 0) {
    return NULL;
  }
  if (format != FILE_FORMAT) {
    lstm_internal_log_refusal("The file of a pair has a format that this version of the library doesn't know.");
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
struct lstm_pair *lstm_pair_open(const char *filepath) {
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
