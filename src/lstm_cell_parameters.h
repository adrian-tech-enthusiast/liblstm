/**
 * @file lstm_cell_parameters.h
 * @brief The weights and biases of a cell, or a gradient, as five layers or as ten lists of numbers.
 *   What works on every weight goes through these, and needs no line for each gate.
 */
#ifndef LSTM_CELL_PARAMETERS_H
#define LSTM_CELL_PARAMETERS_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * How many layers a cell has: the forget gate, the input gate, the candidate, the output gate, and the
 * cell's output, in this order.
 */
#define LSTM_LAYER_COUNT 5

/**
 * Which of the layers is the cell's output, the last one. The others read the input and the hidden
 * state, and this one the hidden state only.
 */
#define LSTM_OUTPUT_LAYER 4

/**
 * How many lists of numbers the layers have: the weights and the bias of each.
 */
#define LSTM_LIST_COUNT (2 * LSTM_LAYER_COUNT)

/**
 * One layer: weights * what it reads + bias.
 */
struct lstm_layer {

  /**
   * The weights: a row for each number that the layer gives, and a column for each that it reads.
   *
   * @var struct matrix *weights.
   */
  struct matrix *weights;

  /**
   * The bias, a number for each row.
   *
   * @var struct vector *bias.
   */
  struct vector *bias;
};

/**
 * The weights or the bias of one layer, as a plain list of numbers.
 */
struct lstm_number_list {

  /**
   * The numbers. They belong to the parameters.
   *
   * @var double *values.
   */
  double *values;

  /**
   * How many there are.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Create the parameters of a cell's sizes, all of them zero.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_trainable_params*
 *   The parameters, which lstm_internal_parameters_destroy() frees; otherwise NULL, when the memory is
 *   missing.
 */
struct lstm_cell_trainable_params *lstm_internal_parameters_create(const struct lstm_cell *cell);

/**
 * Free parameters, also when only a part of them was created.
 *
 * @param struct lstm_cell_trainable_params *parameters
 *   The parameters, or NULL to do nothing.
 */
void lstm_internal_parameters_destroy(struct lstm_cell_trainable_params *parameters);

/**
 * Give the parameters the values that a new cell starts with, as lstm_cell_create() describes them.
 *
 * @param struct lstm_cell_trainable_params *parameters
 *   The parameters, all of them zero.
 * @param vector_uniform_function uniform
 *   The caller's generator, which isn't NULL.
 * @param void *state
 *   The caller's state for the generator.
 */
void lstm_internal_parameters_draw(struct lstm_cell_trainable_params *parameters, vector_uniform_function uniform, void *state);

/**
 * Give one layer of the parameters. Its weights and its bias stay theirs.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters.
 * @param int index
 *   Which one, from 0 to LSTM_LAYER_COUNT - 1.
 *
 * @return struct lstm_layer
 *   The layer.
 */
struct lstm_layer lstm_internal_parameters_layer(const struct lstm_cell_trainable_params *parameters, int index);

/**
 * Give one list of the parameters' numbers.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters.
 * @param int index
 *   Which one, from 0 to LSTM_LIST_COUNT - 1: the weights of the first layer, its bias, the weights of
 *   the second one, and so on.
 *
 * @return struct lstm_number_list
 *   The list.
 */
struct lstm_number_list lstm_internal_parameters_list(const struct lstm_cell_trainable_params *parameters, int index);

/**
 * Set every number to zero.
 *
 * @param struct lstm_cell_trainable_params *parameters
 *   The parameters.
 */
void lstm_internal_parameters_clear(struct lstm_cell_trainable_params *parameters);

#endif // LSTM_CELL_PARAMETERS_H
