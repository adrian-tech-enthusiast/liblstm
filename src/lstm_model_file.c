#include <json.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"
#include "lstm_cell_parameters.h"
#include "lstm_file.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_model_file.h"
#include "lstm_pair_file.h"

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
 * Read the options of the file. lstm_internal_model_create_zeros() looks at their values.
 *
 * @param const struct lstm_file_part *part
 *   The model's object.
 * @param struct lstm_model_options *options
 *   Where they are written.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_options(const struct lstm_file_part *part, struct lstm_model_options *options) {
  int output = 0;
  static const char *const names[] = {"input_size", "states_size", "output_size", "output"};
  int *const places[] = {&options->input_size, &options->states_size, &options->output_size, &output};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    if (lstm_internal_file_read_whole_number(part, names[i], places[i]) != 0) {
      return 1;
    }
  }
  options->output = (enum lstm_output)output;
  if (lstm_internal_file_read_number(part, "learning_rate", &options->learning_rate) != 0) {
    return 1;
  }
  return lstm_internal_file_read_number(part, "gradient_limit", &options->gradient_limit);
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
 * @param const struct lstm_file_part *part
 *   The model's object.
 * @param const struct lstm_model_options *options
 *   The file's options.
 * @param struct file_weights *weights
 *   Where they are written, a list of NULL before. free_weights() frees them, also after a failure.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_weights(const struct lstm_file_part *part, const struct lstm_model_options *options, struct file_weights *weights) {
  for (int i = 0; i < LAYER_COUNT; i++) {
    // A gate reads the input and the hidden state, and the output the hidden state only.
    int is_gate = i < LAYER_COUNT - 1;
    int rows = (is_gate != 0) ? options->states_size : options->output_size;
    int input_columns = (is_gate != 0) ? options->input_size : 0;
    struct matrix *matrix = matrix_get_and_unserialize_from_json_object(matrix_names[i], part->object);
    weights->matrices[i] = matrix;
    if (matrix == NULL || matrix->rows != rows || matrix->columns - options->states_size != input_columns) {
      lstm_internal_file_log_member(part, "The file of a model needs a matrix that fits its sizes, with this name", matrix_names[i]);
      return 1;
    }
    struct vector *bias = vector_get_and_unserialize_from_json_object(bias_names[i], part->object);
    weights->biases[i] = bias;
    if (bias == NULL || bias->capacity != rows) {
      lstm_internal_file_log_member(part, "The file of a model needs a list of numbers that fits its sizes, with this name", bias_names[i]);
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
struct json *lstm_internal_model_file_create_object(const struct lstm_model *model) {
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
  return lstm_internal_file_create_object(members, MEMBER_COUNT);
}

/** {@inheritdoc} */
struct lstm_model *lstm_internal_model_file_read_object(const struct lstm_file_part *part) {
  int format = 0;
  if (lstm_internal_file_read_whole_number(part, "format", &format) != 0) {
    return NULL;
  }
  if (format != FILE_FORMAT) {
    lstm_internal_log_refusal("The file of a model has a format that this version of the library doesn't know.");
    return NULL;
  }
  struct lstm_model_options options = {.input_size = 0, .states_size = 0, .output_size = 0, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.0, .gradient_limit = 0.0};
  if (read_options(part, &options) != 0) {
    return NULL;
  }
  struct file_weights weights = {.matrices = {NULL}, .biases = {NULL}};
  int status = read_weights(part, &options, &weights);

  // Every name is there. So when there are no more members, none stands twice and none is unknown.
  if (status == 0 && json_count(part->object) != MEMBER_COUNT) {
    lstm_internal_log_refusal("The file of a model has a member that this version of the library doesn't know, or one twice.");
    status = 1;
  }
  struct lstm_model *model = (status == 0) ? lstm_internal_model_create_zeros(&options) : NULL;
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
int lstm_model_save(const struct lstm_model *model, const char *filepath) {
  if (model == NULL || filepath == NULL) {
    lstm_internal_log_refusal("Saving a model needs the model and the path of a file.");
    return 1;
  }
  struct json *object = lstm_internal_model_file_create_object(model);
  return lstm_internal_file_save(object, filepath);
}

/** {@inheritdoc} */
struct lstm_model *lstm_model_open(const char *filepath) {
  if (filepath == NULL) {
    lstm_internal_log_refusal("Opening a model needs the path of a file.");
    return NULL;
  }
  struct json *file = lstm_internal_file_open(filepath);
  if (file == NULL) {
    return NULL;
  }
  struct lstm_model *model = NULL;
  if (lstm_internal_file_is_pair(file) != 0) {
    lstm_internal_log_refusal("The file holds an encoder-decoder, and not one model. lstm_pair_open() opens it.");
  } else {
    const struct lstm_file_part part = {.object = file, .path = ""};
    model = lstm_internal_model_file_read_object(&part);
  }
  json_destroy(file);
  return model;
}
