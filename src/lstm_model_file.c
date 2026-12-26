#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <allocator.h>
#include <filehelper.h>
#include <json.h>
#include <logger.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"
#include "lstm_cell_trainable_params.h"
#include "lstm_model_internal.h"

/**
 * The format of the files that this version writes and reads. A change that an older version can't read
 * gets the next number.
 */
#define FILE_FORMAT 1

/**
 * How many matrices a model has, and how many biases: one of each for the four gates and for the output.
 */
#define LAYER_COUNT 5

/**
 * Where the weights begin among the members of the file, behind the format and the six options, and how
 * many members there are.
 */
#define FIRST_WEIGHTS 7
#define MEMBER_COUNT (FIRST_WEIGHTS + (2 * LAYER_COUNT))

/**
 * Room for a reason of libjson or of the system, and for a message with it. A path in it that is too long
 * loses its end.
 */
#define REASON_SIZE 400
#define MESSAGE_SIZE 512

/**
 * The names of the matrices in the file, in the order of struct lstm_cell_trainable_params. The last one is
 * the output's.
 */
static const char *const matrix_names[LAYER_COUNT] = {"w_f", "w_i", "w_c", "w_o", "w_y"};

/**
 * The names of the biases in the file, in the same order.
 */
static const char *const bias_names[LAYER_COUNT] = {"b_f", "b_i", "b_c", "b_o", "b_y"};

/**
 * The weights and biases of a file.
 */
struct file_weights {

  /**
   * The matrices, in the order of matrix_names.
   *
   * @var struct matrix *matrices[LAYER_COUNT].
   */
  struct matrix *matrices[LAYER_COUNT];

  /**
   * The biases, in the order of bias_names.
   *
   * @var struct vector *biases[LAYER_COUNT].
   */
  struct vector *biases[LAYER_COUNT];
};

/**
 * Log why a call is refused.
 *
 * @param const char *reason
 *   The reason.
 */
static void log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, "lstm", reason, 0);
}

/**
 * Log what is wrong with a file, or with one of its members.
 *
 * @param const char *beginning
 *   The first words of the message.
 * @param const char *detail
 *   What stands behind them: a reason, or the name of a member.
 */
static void log_detail(const char *beginning, const char *detail) {
  char message[MESSAGE_SIZE];
  (void)snprintf(message, sizeof(message), "%s: %s", beginning, detail);
  log_refusal(message);
}

/**
 * Give a list of a model's matrices and biases, which stay the model's.
 *
 * @param const struct lstm_cell_trainable_params *params
 *   The model's weights and biases.
 *
 * @return struct file_weights
 *   The list.
 */
static struct file_weights list_weights(const struct lstm_cell_trainable_params *params) {
  struct file_weights weights = {
    .matrices = {params->w_f, params->w_i, params->w_c, params->w_o, params->w_y},
    .biases = {params->b_f, params->b_i, params->b_c, params->b_o, params->b_y},
  };
  return weights;
}

/**
 * Write a model as text.
 *
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return char*
 *   The text, which allocator_free() frees; otherwise NULL, when the memory is missing or a number isn't
 *   finite.
 */
static char *write_text(const struct lstm_model *model) {
  // The format comes first, then the options.
  const struct lstm_cell *cell = model->cell;
  struct json *members[MEMBER_COUNT] = {
    json_object_number("format", FILE_FORMAT),
    json_object_number("input_size", cell->input_size),
    json_object_number("states_size", cell->states_size),
    json_object_number("output_size", cell->output_size),
    json_object_number("output", (double)cell->output_kind),
    json_object_number("learning_rate", cell->learning_rate),
    json_object_number("gradient_limit", model->gradient_limit),
  };

  // Then the weights and biases. Each number gets as many digits as it needs to be read back exactly.
  struct file_weights weights = list_weights(cell->params);
  for (int i = 0; i < LAYER_COUNT; i++) {
    int position = FIRST_WEIGHTS + (2 * i);
    members[position] = matrix_serialize_to_json_object(matrix_names[i], weights.matrices[i]);
    members[position + 1] = vector_serialize_to_json_object(bias_names[i], weights.biases[i]);
  }

  // The object takes all of them, or none when one is NULL.
  struct json *file = json_empty_object();
  if (json_push_multiple(file, members, MEMBER_COUNT) != 0) {
    json_destroy_multiple(members, MEMBER_COUNT);
    json_destroy(file);
    return NULL;
  }
  char *text = json_encode(file);
  json_destroy(file);
  return text;
}

/** {@inheritdoc} */
int lstm_model_save(const struct lstm_model *model, const char *filepath) {
  if (model == NULL || filepath == NULL) {
    log_refusal("Saving a model needs the model and the path of a file.");
    return 1;
  }
  char *text = write_text(model);
  if (text == NULL) {
    log_refusal("A model can't be written: the memory is missing, or one of its numbers isn't finite.");
    return 1;
  }

  // The text goes into another file first. That one gets the name only when it is complete, so an earlier
  // file stays as it was until then.
  char reason[REASON_SIZE];
  FILE *stream = file_start(filepath);
  if (stream == NULL) {
    (void)file_error_text(filepath, reason, sizeof(reason)); // It fails only when a path loses its end.
    log_detail("The file of a model can't be written", reason);
    allocator_free(text);
    return 1;
  }
  int is_written = fputs(text, stream) >= 0;
  int status = file_finish(stream, filepath, is_written, 1);
  if (status != 0) {
    (void)file_error_text(filepath, reason, sizeof(reason)); // As above.
    log_detail("The file of a model can't be written", reason);
  }
  allocator_free(text);
  return status;
}

/**
 * Read a number of the file.
 *
 * @param struct json *file
 *   The file's object.
 * @param const char *name
 *   The number's name.
 * @param double *value_out
 *   Where the number is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_number(struct json *file, const char *name, double *value_out) {
  const struct json *node = json_find_node(file, name, '.');
  if (json_node_to_double(node, value_out) != 0) {
    log_detail("The file of a model needs a number with this name", name);
    return 1;
  }
  return 0;
}

/**
 * Read a whole number of the file that fits into an int.
 *
 * @param struct json *file
 *   The file's object.
 * @param const char *name
 *   The number's name.
 * @param int *value_out
 *   Where the number is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_whole_number(struct json *file, const char *name, int *value_out) {
  double value = 0.0;
  if (read_number(file, name, &value) != 0) {
    return 1;
  }
  if (value < 0.0 || value > INT_MAX || value != floor(value)) {
    log_detail("The file of a model needs a whole number with this name", name);
    return 1;
  }
  *value_out = (int)value;
  return 0;
}

/**
 * Read the options of the file. lstm_model_create_zeros() looks at their values.
 *
 * @param struct json *file
 *   The file's object.
 * @param struct lstm_model_options *options
 *   Where they are written.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_options(struct json *file, struct lstm_model_options *options) {
  int output = 0;
  static const char *const names[] = {"input_size", "states_size", "output_size", "output"};
  int *const places[] = {&options->input_size, &options->states_size, &options->output_size, &output};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    if (read_whole_number(file, names[i], places[i]) != 0) {
      return 1;
    }
  }
  options->output = (enum lstm_output)output;
  if (read_number(file, "learning_rate", &options->learning_rate) != 0) {
    return 1;
  }
  return read_number(file, "gradient_limit", &options->gradient_limit);
}

/**
 * Free the weights of a file.
 *
 * @param struct file_weights *weights
 *   The weights. Those that are NULL are left out.
 */
static void free_weights(struct file_weights *weights) {
  for (int i = 0; i < LAYER_COUNT; i++) {
    matrix_destroy(weights->matrices[i]);
    vector_destroy(weights->biases[i]);
  }
}

/**
 * Read the weights and biases of the file, and compare their shapes with the options.
 *
 * They are read before the model exists: so a file with wrong sizes takes no more memory than its own
 * numbers need.
 *
 * @param struct json *file
 *   The file's object.
 * @param const struct lstm_model_options *options
 *   The file's options.
 * @param struct file_weights *weights
 *   Where they are written, a list of NULL before. free_weights() frees them, also after a failure.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_weights(struct json *file, const struct lstm_model_options *options, struct file_weights *weights) {
  for (int i = 0; i < LAYER_COUNT; i++) {
    // A gate reads the input and the hidden state, and the output the hidden state only.
    int is_gate = i < LAYER_COUNT - 1;
    int rows = (is_gate != 0) ? options->states_size : options->output_size;
    int input_columns = (is_gate != 0) ? options->input_size : 0;
    struct matrix *matrix = matrix_get_and_unserialize_from_json_object(matrix_names[i], file);
    weights->matrices[i] = matrix;
    if (matrix == NULL || matrix->rows != rows || matrix->columns - options->states_size != input_columns) {
      log_detail("The file of a model needs a matrix that fits its sizes, with this name", matrix_names[i]);
      return 1;
    }
    struct vector *bias = vector_get_and_unserialize_from_json_object(bias_names[i], file);
    weights->biases[i] = bias;
    if (bias == NULL || bias->capacity != rows) {
      log_detail("The file of a model needs a list of numbers that fits its sizes, with this name", bias_names[i]);
      return 1;
    }
  }
  return 0;
}

/**
 * Make a model of a file's object.
 *
 * @param struct json *file
 *   The object.
 *
 * @return struct lstm_model*
 *   The model; otherwise NULL, and the reason is logged.
 */
static struct lstm_model *read_model(struct json *file) {
  int format = 0;
  if (read_whole_number(file, "format", &format) != 0) {
    return NULL;
  }
  if (format != FILE_FORMAT) {
    log_refusal("The file of a model has a format that this version of the library doesn't know.");
    return NULL;
  }
  struct lstm_model_options options = {.input_size = 0, .states_size = 0, .output_size = 0, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.0, .gradient_limit = 0.0};
  if (read_options(file, &options) != 0) {
    return NULL;
  }
  struct file_weights weights = {.matrices = {NULL}, .biases = {NULL}};
  int status = read_weights(file, &options, &weights);

  // Every name is there. So when there are no more members, none stands twice and none is unknown.
  if (status == 0 && json_count(file) != MEMBER_COUNT) {
    log_refusal("The file of a model has a member that this version of the library doesn't know, or one twice.");
    status = 1;
  }
  struct lstm_model *model = (status == 0) ? lstm_model_create_zeros(&options) : NULL;
  if (model != NULL) {
    struct file_weights places = list_weights(model->cell->params);
    for (int i = 0; i < LAYER_COUNT; i++) {
      // Both refuse only another shape, and these are compared already.
      (void)matrix_copy(weights.matrices[i], places.matrices[i]);
      (void)vector_copy(weights.biases[i], places.biases[i]);
    }
  }
  free_weights(&weights);
  return model;
}

/** {@inheritdoc} */
struct lstm_model *lstm_model_open(const char *filepath) {
  if (filepath == NULL) {
    log_refusal("Opening a model needs the path of a file.");
    return NULL;
  }
  struct json_error error;
  struct json *file = json_open_with_error(filepath, &error);
  if (file == NULL) {
    char reason[REASON_SIZE];
    (void)json_error_text(&error, reason, sizeof(reason)); // JSON_ERROR_TEXT_SIZE bytes are enough.
    log_detail("The file of a model can't be read", reason);
    return NULL;
  }
  struct lstm_model *model = read_model(file);
  json_destroy(file);
  return model;
}
