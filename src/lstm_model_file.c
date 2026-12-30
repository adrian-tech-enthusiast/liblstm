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
 * @file lstm_model_file.c
 * @brief The file of a model: its options, its weights and its biases, each with a name. The README
 *   describes it.
 */

#include <json.h>
#include <matrixmath_serializer.h>
#include "lstm_cell_parameters.h"
#include "lstm_file.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_model_file.h"

/**
 * The format of the files that this version writes and reads. A change that an older version can't
 * read gets the next number.
 */
#define FILE_FORMAT 1

/**
 * How many members the object of a model has: the format, the six options and the layers.
 */
#define MEMBER_COUNT (7 + LSTM_LIST_COUNT)

/**
 * What the members of one layer are called.
 */
struct layer_names {

  /**
   * The name of the weights.
   *
   * @var const char *weights.
   */
  const char *weights;

  /**
   * The name of the bias.
   *
   * @var const char *bias.
   */
  const char *bias;
};

/**
 * The names in the file, each at its place of enum lstm_layer_index. The candidate is called c
 * there.
 */
static const struct layer_names layer_names[LSTM_LAYER_COUNT] = {
  [LSTM_FORGET_GATE] = {.weights = "w_f", .bias = "b_f"},
  [LSTM_INPUT_GATE] = {.weights = "w_i", .bias = "b_i"},
  [LSTM_CANDIDATE] = {.weights = "w_c", .bias = "b_c"},
  [LSTM_OUTPUT_GATE] = {.weights = "w_o", .bias = "b_o"},
  [LSTM_CELL_OUTPUT] = {.weights = "w_y", .bias = "b_y"},
};

/**
 * Add the format and the options of a model to its object.
 *
 * @param struct json *object
 *   The object, or NULL when its memory was missing.
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return int
 *   How many of them couldn't be added, because the memory is missing or a number isn't finite.
 */
static int add_options(struct json *object, const struct lstm_model *model) {
  const struct lstm_cell *cell = model->cell;
  int failure_count = lstm_internal_file_add_number(object, "format", FILE_FORMAT);
  failure_count += lstm_internal_file_add_number(object, "input_size", cell->input_size);
  failure_count += lstm_internal_file_add_number(object, "states_size", cell->states_size);
  failure_count += lstm_internal_file_add_number(object, "output_size", cell->output_size);
  failure_count += lstm_internal_file_add_number(object, "output", (double)cell->output_kind);
  failure_count += lstm_internal_file_add_number(object, "learning_rate", cell->learning_rate);
  failure_count += lstm_internal_file_add_number(object, "gradient_limit", model->gradient_limit);
  return failure_count;
}

/**
 * Add the weights and the bias of each layer. Each number gets as many digits as it needs to be
 * read back exactly.
 *
 * @param struct json *object
 *   The object, or NULL when its memory was missing.
 * @param const struct lstm_cell_trainable_params *parameters
 *   The weights and biases.
 *
 * @return int
 *   How many of them couldn't be added, because the memory is missing or a number isn't finite.
 */
static int add_layers(struct json *object, const struct lstm_cell_trainable_params *parameters) {
  int failure_count = 0;
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    struct json *weights = matrix_to_json(parameters->layers[i].weights);
    failure_count += json_object_add(object, layer_names[i].weights, weights);
    struct json *bias = vector_to_json(parameters->layers[i].bias);
    failure_count += json_object_add(object, layer_names[i].bias, bias);
  }
  return failure_count;
}

/** {@inheritdoc} */
struct json* lstm_internal_model_file_create_object(const struct lstm_model *model) {
  // A part that is missing counts as a failure when it is added, and so does the object itself.
  struct json *object = json_object();
  int failure_count = add_options(object, model);
  failure_count += add_layers(object, model->cell->params);
  if (failure_count != 0) {
    json_destroy(object);
    return NULL;
  }
  return object;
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
 * Tell whether a layer's weights have the shape that the options ask for.
 *
 * @param const struct matrix *weights
 *   The weights.
 * @param const struct lstm_model_options *options
 *   The file's options.
 * @param int index
 *   Which layer it is.
 *
 * @return int
 *   1 when they have; otherwise 0.
 */
static int has_right_shape(const struct matrix *weights, const struct lstm_model_options *options, int index) {
  // A gate reads the input and the hidden state, and the output the hidden state only.
  int rows = (index == LSTM_CELL_OUTPUT) ? options->output_size : options->states_size;
  int input_columns = (index == LSTM_CELL_OUTPUT) ? 0 : options->input_size;

  // input_size + states_size may not fit into an int, so the states are subtracted.
  return weights->rows == rows && weights->columns - options->states_size == input_columns;
}

/**
 * Read one layer of the file, and compare its shape with the options.
 *
 * @param const struct lstm_file_part *part
 *   The model's object.
 * @param const struct lstm_model_options *options
 *   The file's options.
 * @param int index
 *   Which layer.
 * @param struct lstm_layer *layer
 *   Where it is written, also a part of it after a failure.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_layer(const struct lstm_file_part *part, const struct lstm_model_options *options, int index, struct lstm_layer *layer) {
  struct layer_names names = layer_names[index];
  const struct json *rows = json_find_node(part->object, names.weights, '\0');
  layer->weights = matrix_from_json(rows);
  if (layer->weights == NULL || !has_right_shape(layer->weights, options, index)) {
    lstm_internal_file_log_member(part, "The file needs a matrix that fits the model's sizes, with this name", names.weights);
    return 1;
  }
  const struct json *numbers = json_find_node(part->object, names.bias, '\0');
  layer->bias = vector_from_json(numbers);
  if (layer->bias == NULL || layer->bias->count != layer->weights->rows) {
    lstm_internal_file_log_member(part, "The file needs a list of numbers that fits the model's sizes, with this name", names.bias);
    return 1;
  }
  return 0;
}

/**
 * Read the layers of the file, and see that it has nothing else.
 *
 * @param const struct lstm_file_part *part
 *   The model's object, whose format and options are read.
 * @param const struct lstm_model_options *options
 *   The file's options.
 * @param struct lstm_layer *layers
 *   Where the LSTM_LAYER_COUNT layers are written, all of them NULL before. free_layers() frees
 *   them, also after a failure.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int read_layers(const struct lstm_file_part *part, const struct lstm_model_options *options, struct lstm_layer *layers) {
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    if (read_layer(part, options, i, &layers[i]) != 0) {
      return 1;
    }
  }

  // Every name is there. So when there are no more members, none stands twice and none is unknown.
  if (json_count(part->object) != MEMBER_COUNT) {
    return lstm_internal_refuse("The model in the file has a member that this version of the library doesn't know, or one twice.");
  }
  return 0;
}

/**
 * Free the layers of a file.
 *
 * @param const struct lstm_layer *layers
 *   The layers. What is NULL is left out.
 */
static void free_layers(const struct lstm_layer *layers) {
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    matrix_destroy(layers[i].weights);
    vector_destroy(layers[i].bias);
  }
}

/**
 * Create a model with the options and the layers of a file.
 *
 * @param const struct lstm_model_options *options
 *   The options.
 * @param const struct lstm_layer *layers
 *   The layers, which fit the options.
 *
 * @return struct lstm_model*
 *   The model; otherwise NULL, and the reason is logged.
 */
static struct lstm_model* create_model(const struct lstm_model_options *options, const struct lstm_layer *layers) {
  struct lstm_model *model = lstm_internal_model_create_zeros(options);
  if (model == NULL) {
    return NULL;
  }
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    struct lstm_layer place = model->cell->params->layers[i];

    // Both refuse only another shape, and these are compared already.
    (void)matrix_copy(layers[i].weights, place.weights);
    (void)vector_copy(layers[i].bias, place.bias);
  }
  return model;
}

/** {@inheritdoc} */
struct lstm_model* lstm_internal_model_file_read_object(const struct lstm_file_part *part) {
  if (lstm_internal_file_check_format(part, FILE_FORMAT, "The model in the file has a format that this version of the library doesn't know.") != 0) {
    return NULL;
  }
  struct lstm_model_options options = {.input_size = 0, .states_size = 0, .output_size = 0, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.0, .gradient_limit = 0.0};
  if (read_options(part, &options) != 0) {
    return NULL;
  }

  // The layers are read before the model exists. So a file with wrong sizes takes no more memory
  // than its own numbers need.
  struct lstm_layer layers[LSTM_LAYER_COUNT] = {{.weights = NULL, .bias = NULL}};
  struct lstm_model *model = NULL;
  if (read_layers(part, &options, layers) == 0) {
    model = create_model(&options, layers);
  }
  free_layers(layers);
  return model;
}

/** {@inheritdoc} */
int lstm_model_save(const struct lstm_model *model, const char *filepath) {
  if (model == NULL || filepath == NULL) {
    return lstm_internal_refuse("Saving a model needs the model and the path of a file.");
  }
  struct json *object = lstm_internal_model_file_create_object(model);
  return lstm_internal_file_save(object, filepath);
}

/** {@inheritdoc} */
struct lstm_model* lstm_model_open(const char *filepath) {
  if (filepath == NULL) {
    lstm_internal_log_refusal("Opening a model needs the path of a file.");
    return NULL;
  }
  struct json *file = lstm_internal_file_open(filepath);
  if (file == NULL) {
    return NULL;
  }
  struct lstm_model *model = NULL;
  if (lstm_internal_file_is_pair(file)) {
    lstm_internal_log_refusal("The file holds an encoder-decoder, and not one model. lstm_pair_open() opens it.");
  } else {
    const struct lstm_file_part part = {.object = file, .path = ""};
    model = lstm_internal_model_file_read_object(&part);
  }
  json_destroy(file);
  return model;
}
