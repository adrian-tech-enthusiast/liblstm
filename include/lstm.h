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
 * @file lstm.h
 * @brief Long short-term memory (LSTM): a model that reads a sequence step by step, keeps a memory
 *   of it, and learns from its mistakes.
 *
 * Most programs need only the model: lstm_model_create(), lstm_model_train() and
 * lstm_model_predict(). Two of them make a pair, which turns a sequence into another one:
 * lstm_pair_create() and so on. A model works with one cell, whose functions are here too, for a
 * program that wants to see each step.
 *
 * The cell has a forget gate, an input gate and an output gate, a candidate for its memory, and a
 * dense layer that turns its hidden state into the output of each step. It trains with the gradient
 * of the whole sequence, sent back through every step, and plain gradient descent. Its weights and
 * biases are its parameters, "params" in the names here.
 *
 * - **Refusals:** a function that refuses its arguments returns 1 or NULL, changes no weight, and
 *   draws no random number. A struct that is only set to zero is refused like a missing one, and so
 *   is a matrix or a vector without its array. The reason is logged with
 *   `logger_log(LOGGER_ERROR, "lstm", ...)`, and the logger stays silent until a program adds a
 *   destination.
 * - **The same again:** the library draws no random number of its own and reads no clock, so the
 *   same input gives the same result bit for bit.
 * - **Threads:** two threads must not use the same cell, model or pair at the same time, not even
 *   to predict, because it works in its own memory. Two different ones share nothing.
 *
 * @see https://doi.org/10.1162/neco.1997.9.8.1735
 *   Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8).
 * @see https://doi.org/10.1162/089976600300015015
 *   Gers, F. A., Schmidhuber, J. and Cummins, F. (2000). Learning to Forget: Continual Prediction
 *   with LSTM. Neural Computation 12(10). The forget gate, which starts open.
 */

#ifndef LSTM_H
#define LSTM_H

#include <stddef.h>
#include <matrixmath.h>

/**
 * What a cell's output is, which decides how it is shown and what its loss is.
 */
enum lstm_output {

  /**
   * Any number. The loss is the mean squared error.
   */
  LSTM_OUTPUT_NUMBER = 0,

  /**
   * Each output is the probability of a yes: a sigmoid, with the binary cross-entropy as the loss.
   */
  LSTM_OUTPUT_YES_NO = 1,

  /**
   * The outputs are the probabilities of the classes and add up to 1: a softmax, with the
   * cross-entropy as the loss. A single class always has the probability 1, so there is nothing to
   * learn: a yes or no needs one output of the kind above, or two classes.
   */
  LSTM_OUTPUT_CLASS = 2,
};

/**
 * One layer: its weights times the numbers that it reads, plus its bias.
 */
struct lstm_layer {

  /**
   * The weights: a row for each number that the layer gives, and a column for each one that it
   * reads.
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
 * The layers of a cell, in the order in which a step needs them. The forget gate is the first one,
 * because a step begins with what it keeps of its memory. The output is the last one, because it
 * reads the hidden state, which the gates and the candidate make.
 *
 * This order never changes: a new cell draws its weights in it, so the same generator gives the
 * same cell, and the file of a model has its members in it.
 */
enum lstm_layer_index {

  /**
   * The forget gate: how much of the cell state stays.
   */
  LSTM_FORGET_GATE = 0,

  /**
   * The input gate: how much of the candidate goes into the cell state.
   */
  LSTM_INPUT_GATE = 1,

  /**
   * The candidate: what can go into the cell state. It isn't a gate, because it has the new values
   * themselves, and the input gate decides how much of them counts. It is g in the formulas of
   * lstm_cell_forward(), and its weights and bias are `w_c` and `b_c` in the file of a model.
   */
  LSTM_CANDIDATE = 2,

  /**
   * The output gate: how much of the cell state the hidden state shows.
   */
  LSTM_OUTPUT_GATE = 3,

  /**
   * The cell's output, which turns the hidden state into the raw output.
   */
  LSTM_CELL_OUTPUT = 4,
};

/**
 * How many layers a cell has.
 */
#define LSTM_LAYER_COUNT 5

/**
 * The weights and biases of a cell, or a gradient, which has one value for each of them.
 */
struct lstm_cell_trainable_params {

  /**
   * The layers, each at its place of enum lstm_layer_index, such as
   * layers[LSTM_FORGET_GATE].weights.
   *
   * The weights of the first four have states_size rows, and input_size + states_size columns:
   * first the input's, then those of the hidden state before the step. Those of the output have
   * output_size rows and states_size columns.
   *
   * @var struct lstm_layer layers[LSTM_LAYER_COUNT].
   */
  struct lstm_layer layers[LSTM_LAYER_COUNT];
};

/**
 * One step of a sequence, in the order in which it is computed: what the cell remembered, what its
 * gates said, what it remembers now, and what it gave. The cell makes its steps and owns them.
 */
struct lstm_cell_step {

  /**
   * The hidden state before the step, states_size values.
   *
   * @var struct vector *hidden_state_before.
   */
  struct vector *hidden_state_before;

  /**
   * The cell state before the step, states_size values.
   *
   * @var struct vector *cell_state_before.
   */
  struct vector *cell_state_before;

  /**
   * What the gates and the candidate read: the step's input, followed by the hidden state before
   * the step.
   *
   * @var struct vector *gate_input.
   */
  struct vector *gate_input;

  /**
   * What the forget gate gave, states_size values from 0 to 1.
   *
   * @var struct vector *forget_gate.
   */
  struct vector *forget_gate;

  /**
   * What the input gate gave, states_size values from 0 to 1.
   *
   * @var struct vector *input_gate.
   */
  struct vector *input_gate;

  /**
   * The candidate for the cell state, states_size values from -1 to 1.
   *
   * @var struct vector *candidate.
   */
  struct vector *candidate;

  /**
   * What the output gate gave, states_size values from 0 to 1.
   *
   * @var struct vector *output_gate.
   */
  struct vector *output_gate;

  /**
   * The cell state after the step, states_size values.
   *
   * @var struct vector *cell_state_after.
   */
  struct vector *cell_state_after;

  /**
   * The hidden state after the step, states_size values.
   *
   * @var struct vector *hidden_state_after.
   */
  struct vector *hidden_state_after;

  /**
   * The output before its sigmoid or its softmax. For numbers, it is the output itself.
   *
   * @var struct vector *raw_output.
   */
  struct vector *raw_output;

  /**
   * The output of the step, output_size values: numbers or probabilities, by the cell's kind of
   * output.
   *
   * @var struct vector *output.
   */
  struct vector *output;

  /**
   * 1 when an answer was expected at this step; otherwise 0, and the step adds nothing to the loss.
   *
   * @var int has_answer.
   */
  int has_answer;

  /**
   * The gradient of the step's own loss by raw_output. It counts only when has_answer is 1.
   *
   * @var struct vector *error.
   */
  struct vector *error;
};

/**
 * What the backward pass keeps between two steps. Only the library reads it.
 */
struct lstm_cell_workspace;

/**
 * What a new cell is like.
 */
struct lstm_cell_options {

  /**
   * How many numbers one step of a sequence reads, at least 1.
   *
   * @var int input_size.
   */
  int input_size;

  /**
   * How many numbers the hidden state has, and the cell state too, at least 1. Together with
   * input_size, it must fit into an int.
   *
   * @var int states_size.
   */
  int states_size;

  /**
   * How many numbers one step gives, at least 1. For classes, it is the number of classes.
   *
   * @var int output_size.
   */
  int output_size;

  /**
   * What the output is, which also decides the loss.
   *
   * @var enum lstm_output output.
   */
  enum lstm_output output;

  /**
   * How far one update follows the gradient, finite and not negative.
   *
   * @var double learning_rate.
   */
  double learning_rate;
};

/**
 * An LSTM cell: its sizes, its weights, and the steps of the last sequence. It owns everything that
 * it points to.
 */
struct lstm_cell {

  /**
   * How many numbers one step reads.
   *
   * @var int input_size.
   */
  int input_size;

  /**
   * How many numbers the hidden state has, and the cell state too.
   *
   * @var int states_size.
   */
  int states_size;

  /**
   * How many numbers one step gives.
   *
   * @var int output_size.
   */
  int output_size;

  /**
   * What the output is. A program may change it between two sequences.
   *
   * @var enum lstm_output output_kind.
   */
  enum lstm_output output_kind;

  /**
   * How far one update follows the gradient. A program may change it between two updates.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weights and biases that the training adjusts.
   *
   * @var struct lstm_cell_trainable_params *params.
   */
  struct lstm_cell_trainable_params *params;

  /**
   * The gradient that the last lstm_cell_backward() gave. After a call that failed, its numbers
   * have no meaning.
   *
   * @var struct lstm_cell_trainable_params *gradients.
   */
  struct lstm_cell_trainable_params *gradients;

  /**
   * How many steps the sequence in the cell has. It is 0 when there is none: in a new cell, after a
   * sequence that was refused or failed, and after an update, because the steps were computed with
   * the weights before it.
   *
   * @var int step_count.
   */
  int step_count;

  /**
   * How many steps the cell has memory for, at least 1. A longer sequence adds the steps that are
   * missing, and each later sequence uses them again.
   *
   * @var int step_capacity.
   */
  int step_capacity;

  /**
   * The steps, step_capacity of them. The first step_count hold the sequence.
   *
   * @var struct lstm_cell_step **steps.
   */
  struct lstm_cell_step **steps;

  /**
   * The memory that the backward pass works in.
   *
   * @var struct lstm_cell_workspace *workspace.
   */
  struct lstm_cell_workspace *workspace;
};

/**
 * How well a cell did on a sequence.
 */
struct lstm_cell_training_result {

  /**
   * The mean loss of the steps that have an expected output: the mean squared error, the mean
   * binary cross-entropy of the outputs, or the cross-entropy, by the kind of output.
   *
   * @var double loss.
   */
  double loss;

  /**
   * For classes, the exponential of the loss: among how many equally likely classes a cell that is
   * as unsure as this one would have to choose. It is infinite from a loss of 709.8 on, whose
   * exponential is too large for a double. For the other kinds it has no meaning, and is NAN.
   *
   * @var double perplexity.
   */
  double perplexity;

  /**
   * The share of right answers, from 0 to 1, among the steps that have an expected output. A number
   * is right when it is less than 0.001 away. A yes or no is right when it is on the right side of
   * 0.5, which itself counts as a yes. A step with classes is right when its likeliest class is the
   * expected one; the first of several that are equally likely counts.
   *
   * @var double accuracy.
   */
  double accuracy;
};

/**
 * Create a new LSTM cell.
 *
 * The weights are drawn evenly between -r and r, with r = sqrt(6 / (inputs + outputs)) of their
 * matrix. The forget gate's bias starts at 1, so that the memory lasts from the start; the other
 * biases start at 0.
 *
 * @param const struct lstm_cell_options *options
 *   What it is like. The cell keeps a copy.
 * @param vector_uniform_function uniform
 *   The caller's generator for the first weights: it returns a value in [0, 1), and keeps its state
 *   in the state argument. It is called only when everything else has worked.
 * @param void *state
 *   The caller's state for the generator. The library never frees it.
 *
 * @return struct lstm_cell*
 *   The cell, which lstm_cell_destroy() frees; otherwise NULL, when a pointer but the state is
 *   NULL, an option isn't what its comment asks for, the memory is missing, or the generator gives
 *   a number outside of [0, 1).
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot, X. and Bengio, Y. (2010). Understanding the difficulty of training deep feedforward
 *   neural networks. Equation 16.
 * @see https://proceedings.mlr.press/v37/jozefowicz15.html
 *   Jozefowicz, R., Zaremba, W. and Sutskever, I. (2015). An Empirical Exploration of Recurrent
 *   Network Architectures. The forget gate's bias of 1.
 */
struct lstm_cell* lstm_cell_create(const struct lstm_cell_options *options, vector_uniform_function uniform, void *state);

/**
 * Free a cell and everything in it.
 *
 * @param struct lstm_cell *cell
 *   The cell, or NULL to do nothing.
 */
void lstm_cell_destroy(struct lstm_cell *cell);

/**
 * Set the two states before the first step to zero, so that the next sequence starts without a
 * memory.
 *
 * A new cell has these zeros already, and no function of the library changes them. Only a program
 * that has written its own values into the first step's hidden_state_before and cell_state_before
 * needs it.
 *
 * @param struct lstm_cell *cell
 *   The cell. NULL is refused.
 *
 * @return int
 *   0 on success; otherwise 1.
 */
int lstm_cell_reset(struct lstm_cell *cell);

/**
 * Run a sequence through the cell. Each step's output is then in cell->steps[step]->output.
 *
 * With x = [input, h], the input followed by the hidden state before the step, one step computes:
 *
 *   f = sigmoid(Wf * x + bf)        i = sigmoid(Wi * x + bi)
 *   g = tanh(Wg * x + bg)           o = sigmoid(Wo * x + bo)
 *   c = f * (the c before) + i * g  h = o * tanh(c)
 *   raw output = Wy * h + by
 *
 * where f, i and o are the forget, the input and the output gate, g is the candidate, and c is the
 * cell state. The output is the raw output, its sigmoid or its softmax, by the cell's kind of
 * output.
 *
 * @param struct lstm_cell *cell
 *   The cell. It starts from the states before its first step, which are zero unless the program
 *   sets others. Those must be finite.
 * @param struct vector *const *inputs
 *   One vector for each step, with input_size finite numbers. All of them are copied before the
 *   first step runs, so one can be a vector of the cell itself, such as the output of an earlier
 *   step.
 * @param int step_count
 *   How many steps the sequence has, at least 1. A sequence that is longer than all before it takes
 *   memory for the new steps.
 *
 * @return int
 *   0 on success; otherwise 1, when an argument is refused, the cell's output_kind isn't one of
 *   enum lstm_output, the memory is missing, or a state before the first step or a step's output
 *   isn't a finite number. The cell then holds no sequence, and its weights are as they were.
 */
int lstm_cell_forward(struct lstm_cell *cell, struct vector *const *inputs, int step_count);

/**
 * Compute the gradient of the loss of the sequence that lstm_cell_forward() ran last, by every
 * weight and bias.
 *
 * It goes through the steps from the last to the first, and carries the gradients by the two states
 * from each step to the one before it. The derivation is in docs/, as a PDF and as a picture.
 *
 * @param struct lstm_cell *cell
 *   The cell, after a forward pass. It has kept what it needs of the inputs. After an update it
 *   holds no sequence, and needs a new forward pass first.
 * @param struct vector *const *outputs
 *   The expected output of each step, a vector with output_size finite numbers, or NULL where no
 *   answer is expected. At least one step needs an answer. For a yes or no, each number is from 0
 *   to 1. For classes, they are probabilities whose sum is 1, with an error of at most 1e-9: that
 *   is enough for what a program has computed in double, but not in float. None of them may be the
 *   error of one of the cell's steps: this call writes it, and may give a wrong gradient without a
 *   message.
 *
 * @return struct lstm_cell_trainable_params*
 *   The gradient, all of it finite. It belongs to the cell, which overwrites it in the next call
 *   and frees it. NULL when an argument is refused, the cell holds no sequence, its output_kind
 *   isn't one of enum lstm_output, or the gradient isn't finite, such as for an answer of 1e308.
 */
struct lstm_cell_trainable_params* lstm_cell_backward(struct lstm_cell *cell, struct vector *const *outputs);

/**
 * Take one step of gradient descent: subtract the gradient times the learning rate from every
 * weight and bias. The cell holds no sequence then, because its steps were computed with the old
 * weights.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param const struct lstm_cell_trainable_params *gradients
 *   The gradient, as lstm_cell_backward() gives it, for a cell of the same sizes.
 *
 * @return int
 *   0 on success; otherwise 1, when a pointer is NULL, the gradient comes from a cell of other
 *   sizes, the cell's learning_rate is negative or not finite, or a new weight wouldn't be a finite
 *   number. Every weight is then as it was, and so is the sequence in the cell.
 */
int lstm_cell_update_trainable_params(struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients);

/**
 * Train a cell with one sequence: set the first states to zero, run the sequence, compute the loss
 * and its gradient, and take one step against it.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *inputs
 *   The input of each step, as for lstm_cell_forward().
 * @param struct vector *const *outputs
 *   The expected output of each step, as for lstm_cell_backward(). None of them may be a vector of
 *   the cell itself, such as the output of a step. The sequence runs first and writes there, and
 *   the cell would learn the wrong numbers without a message. Give a copy.
 * @param int step_count
 *   How many steps the sequence has, at least 1.
 *
 * @return struct lstm_cell_training_result*
 *   How well the cell did before the update, which lstm_cell_training_result_destroy() frees. NULL
 *   when one of the three functions refuses, the memory is missing, or the loss isn't a finite
 *   number. Every weight is then as it was. The cell holds no sequence after the call, but the
 *   numbers of its steps are still there to be read.
 */
struct lstm_cell_training_result* lstm_cell_train(struct lstm_cell *cell, struct vector *const *inputs, struct vector *const *outputs, int step_count);

/**
 * Free a training result.
 *
 * @param struct lstm_cell_training_result *training_result
 *   The result, or NULL to do nothing.
 */
void lstm_cell_training_result_destroy(struct lstm_cell_training_result *training_result);

/**
 * Print a training result to stdout, one line for each of its numbers.
 *
 * @param const struct lstm_cell_training_result *training_result
 *   The result, or NULL to print nothing.
 */
void lstm_cell_training_result_print(const struct lstm_cell_training_result *training_result);

/**
 * Print a cell's sizes, weights and biases to stdout.
 *
 * @param const struct lstm_cell *cell
 *   The cell, or NULL to print nothing.
 */
void lstm_cell_print(const struct lstm_cell *cell);

/**
 * What a new model is like.
 */
struct lstm_model_options {

  /**
   * How many numbers one step of a sequence reads, at least 1.
   *
   * @var int input_size.
   */
  int input_size;

  /**
   * How many numbers the model's memory has, at least 1: the size of the hidden state, and of the
   * cell state too.
   *
   * @var int states_size.
   */
  int states_size;

  /**
   * How many numbers one step gives, at least 1. For classes, it is the number of classes.
   *
   * @var int output_size.
   */
  int output_size;

  /**
   * What the output is, which also decides the loss.
   *
   * @var enum lstm_output output.
   */
  enum lstm_output output;

  /**
   * How far one update follows the gradient, finite and not negative.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The longest gradient of one update, or 0 for no limit. A longer one is shortened to this
   * length, and keeps its direction, so that one unlucky sequence can't undo the training.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;
};

/**
 * A model that learns from sequences: an LSTM cell, and the settings of its training. Only the
 * library reads its fields.
 */
struct lstm_model;

/**
 * Create a new model. Its first weights are those of lstm_cell_create().
 *
 * @param const struct lstm_model_options *options
 *   What it is like. The model keeps a copy.
 * @param vector_uniform_function uniform
 *   The caller's generator for the first weights: it returns a value in [0, 1), and keeps its state
 *   in the state argument. It is called only when everything else has worked.
 * @param void *state
 *   The caller's state for the generator. The library never frees it.
 *
 * @return struct lstm_model*
 *   The model, which lstm_model_destroy() frees; otherwise NULL, when a pointer but the state is
 *   NULL, an option isn't what its comment asks for, input_size + states_size doesn't fit into an
 *   int, the memory is missing, or the generator gives a number outside of [0, 1).
 */
struct lstm_model* lstm_model_create(const struct lstm_model_options *options, vector_uniform_function uniform, void *state);

/**
 * Take one step of gradient descent with some sequences: against the gradient of the mean of their
 * losses, which is shortened when it is over the gradient limit.
 *
 * A sequence's loss is the mean over its expected outputs, so a long one weighs as much as a short
 * one. After the longest sequence so far, a training asks for no memory. The caller decides which
 * sequences go together, how often they are used, and when to stop.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param struct matrix *const *inputs
 *   The input of each sequence: a matrix with a row for each step and input_size columns, all of
 *   them finite numbers. The sequences may have different lengths.
 * @param struct matrix *const *expected
 *   The expected output of each sequence: a matrix with output_size columns, and from one row to as
 *   many as the input has. The rows belong to the sequence's last steps, and what the model says at
 *   the steps before them doesn't count. For a yes or no, each number is from 0 to 1. For classes,
 *   a row holds probabilities whose sum is 1, with an error of at most 1e-9.
 * @param size_t sequence_count
 *   How many sequences there are, at least 1.
 * @param double *loss_out
 *   Where the mean loss before the step is written, or NULL.
 *
 * @return int
 *   0 on success; otherwise 1, when an argument is refused, the memory is missing, or an output,
 *   the loss, the gradient or a new weight isn't a finite number. The model and loss_out are then
 *   as they were.
 *
 * @see https://proceedings.mlr.press/v28/pascanu13.html
 *   Pascanu, R., Mikolov, T. and Bengio, Y. (2013). On the difficulty of training recurrent neural
 *   networks. Algorithm 1, the limit of the gradient.
 */
int lstm_model_train(struct lstm_model *model, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out);

/**
 * Run a sequence through a model. The model doesn't change, so the same sequence gives the same
 * output again.
 *
 * @param struct lstm_model *model
 *   The model. It works in the memory of its steps, and takes more for a sequence that is longer
 *   than all before it.
 * @param const struct matrix *input
 *   The sequence, as for lstm_model_train().
 *
 * @return struct matrix*
 *   The output, a row with output_size numbers for each step: numbers, the probabilities of a yes,
 *   or the probabilities of the classes. matrix_destroy() frees it. NULL when an argument is
 *   refused, the memory is missing, or an output isn't a finite number.
 */
struct matrix* lstm_model_predict(struct lstm_model *model, const struct matrix *input);

/**
 * Give the options of a model, as they are now.
 *
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return struct lstm_model_options
 *   The options: those that it was created with, but for a learning rate that has changed. All of
 *   them are 0 when the model is NULL, and no model can have those.
 */
struct lstm_model_options lstm_model_get_options(const struct lstm_model *model);

/**
 * Change a model's learning rate, such as to a lower one when the loss doesn't fall any more. The
 * next update uses it, and lstm_model_save() writes it.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param double learning_rate
 *   How far one update follows the gradient, finite and not negative.
 *
 * @return int
 *   0 on success; otherwise 1, when the model is NULL or the number isn't allowed. The model is
 *   then as it was.
 */
int lstm_model_set_learning_rate(struct lstm_model *model, double learning_rate);

/**
 * Free a model and everything in it.
 *
 * @param struct lstm_model *model
 *   The model, or NULL to do nothing.
 */
void lstm_model_destroy(struct lstm_model *model);

/**
 * Write a model into a file: its options, its weights and its biases.
 *
 * The file is JSON with a format number. Every number has as many digits as it needs to be read
 * back exactly, so the opened model predicts and learns bit for bit as this one. The text goes into
 * `<filepath>.unfinished` first, and gets its name only when it is complete and on the disk. So a
 * program that is stopped in the middle, or a full disk, leaves an earlier file as it was.
 *
 * @param const struct lstm_model *model
 *   The model.
 * @param const char *filepath
 *   The path of the file. A file that is there is replaced.
 *
 * @return int
 *   0 on success; otherwise 1, when a pointer is NULL, a weight isn't a finite number, the memory
 *   is missing, or the file can't be written. An earlier file with this name is then as it was,
 *   but for one case: the new file has its name already, and its folder can't be synced.
 */
int lstm_model_save(const struct lstm_model *model, const char *filepath);

/**
 * Open a model that lstm_model_save() wrote.
 *
 * @param const char *filepath
 *   The path of the file.
 *
 * @return struct lstm_model*
 *   The model, which lstm_model_destroy() frees. NULL when the path is NULL, the file can't be
 *   read, the memory is missing, or the file isn't a whole model: when it is cut short, has another
 *   format, misses something or has something unknown, or when its sizes don't fit its numbers.
 */
struct lstm_model* lstm_model_open(const char *filepath);

/**
 * Two models that turn one sequence into another, which may have another length: the encoder reads
 * the question, and the decoder writes the answer. Only the library reads its fields.
 *
 * The decoder starts from the two states that the encoder has after the question, and nothing else
 * goes from one to the other. At each step it gives the probabilities of the next class, and it
 * reads the class of the step before.
 *
 * @see https://arxiv.org/abs/1409.3215
 *   Sutskever, I., Vinyals, O. and Le, Q. V. (2014). Sequence to Sequence Learning with Neural
 *   Networks.
 */
struct lstm_pair;

/**
 * Create a new pair. The first weights are those of lstm_cell_create(), the encoder's before the
 * decoder's.
 *
 * @param const struct lstm_model_options *encoder_options
 *   What the encoder is like. Its outputs aren't used, so its output_size can be 1.
 * @param const struct lstm_model_options *decoder_options
 *   What the decoder is like. It gives classes, so its output is LSTM_OUTPUT_CLASS, and it reads
 *   them again, so its input_size is its output_size. Its states_size and its gradient_limit are
 *   the encoder's. The limit holds for the gradient of both models together.
 * @param vector_uniform_function uniform
 *   The caller's generator for the first weights: it returns a value in [0, 1), and keeps its state
 *   in the state argument. It is called only when everything else has worked.
 * @param void *state
 *   The caller's state for the generator. The library never frees it.
 *
 * @return struct lstm_pair*
 *   The pair, which lstm_pair_destroy() frees; otherwise NULL, when lstm_model_create() refuses one
 *   of the models, the options don't fit each other, the memory is missing, or the generator gives
 *   a number outside of [0, 1).
 */
struct lstm_pair* lstm_pair_create(const struct lstm_model_options *encoder_options, const struct lstm_model_options *decoder_options, vector_uniform_function uniform, void *state);

/**
 * Take one step of gradient descent with some questions and their answers, as lstm_model_train()
 * does.
 *
 * At its first step the decoder reads zeros, and then the row of the answer for the step before:
 * the right class, or the shares of several classes. When it predicts, it always reads a single
 * class, so an answer with shares lets it train with inputs that it never gets there. The gradient
 * of its loss goes back through the decoder, into the encoder's last step and through the encoder.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param struct matrix *const *inputs
 *   The questions: a matrix for each, with a row for each step and the encoder's input_size
 *   columns, all of them finite numbers.
 * @param struct matrix *const *expected
 *   The answers: a matrix for each, with a row for each step and the decoder's output_size columns.
 *   A row holds probabilities whose sum is 1, with an error of at most 1e-9, such as a 1 for the
 *   right class and zeros. An answer can be longer or shorter than its question. A decoder that
 *   shall say where the answer ends needs a class for the end.
 * @param size_t sequence_count
 *   How many there are, at least 1.
 * @param double *loss_out
 *   Where the mean loss before the step is written, or NULL.
 *
 * @return int
 *   0 on success; otherwise 1, when an argument is refused, the memory is missing, or an output,
 *   the loss, the gradient or a new weight isn't a finite number. Both models and loss_out are then
 *   as they were.
 */
int lstm_pair_train(struct lstm_pair *pair, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out);

/**
 * Answer a question. The pair doesn't change, so the same question gets the same answer again.
 *
 * At each step the decoder reads the likeliest class of the step before, the first one when several
 * are equally likely.
 *
 * @param struct lstm_pair *pair
 *   The pair. It works in the memory of its steps, and takes more for a sequence that is longer
 *   than all before it.
 * @param const struct matrix *input
 *   The question, as for lstm_pair_train().
 * @param int step_count
 *   How many steps the answer has, at least 1.
 *
 * @return struct matrix*
 *   The answer, a row with the probabilities of the classes for each step. matrix_destroy() frees
 *   it. NULL when an argument is refused, the memory is missing, or an output isn't a finite
 *   number.
 */
struct matrix* lstm_pair_predict(struct lstm_pair *pair, const struct matrix *input, int step_count);

/**
 * Lend the model that reads the questions, so that lstm_model_get_options() can show its options
 * and lstm_model_save() can save it alone.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 *
 * @return const struct lstm_model*
 *   The encoder, or NULL when the pair is NULL. It belongs to the pair, and is there until
 *   lstm_pair_destroy(). It is const, so that nobody trains or frees it alone.
 */
const struct lstm_model* lstm_pair_get_encoder(const struct lstm_pair *pair);

/**
 * Lend the model that writes the answers, as lstm_pair_get_encoder() lends the other one.
 *
 * It is const for one more reason: it begins each sequence with the states of the pair's last
 * question. So a program that ran it alone would get outputs that depend on that question.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 *
 * @return const struct lstm_model*
 *   The decoder, or NULL when the pair is NULL. It belongs to the pair.
 */
const struct lstm_model* lstm_pair_get_decoder(const struct lstm_pair *pair);

/**
 * Change the learning rates of both models, as lstm_model_set_learning_rate() does for one.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param double encoder_rate
 *   The encoder's learning rate, finite and not negative.
 * @param double decoder_rate
 *   The decoder's learning rate, finite and not negative.
 *
 * @return int
 *   0 on success; otherwise 1, when the pair is NULL or one of the numbers isn't allowed. Both
 *   rates are then as they were.
 */
int lstm_pair_set_learning_rates(struct lstm_pair *pair, double encoder_rate, double decoder_rate);

/**
 * Save a pair into a file, as lstm_model_save() does. lstm_pair_open() makes the same pair of it
 * again.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 * @param const char *filepath
 *   The path of the file.
 *
 * @return int
 *   0 on success; otherwise 1, when an argument is NULL, a weight isn't a finite number, the memory
 *   is missing or the file can't be written. An earlier file with this name is then as it was, but
 *   for the one case of lstm_model_save().
 */
int lstm_pair_save(const struct lstm_pair *pair, const char *filepath);

/**
 * Make a pair of a file that lstm_pair_save() wrote. Every weight is the same bit for bit, so its
 * training can go on.
 *
 * @param const char *filepath
 *   The path of the file.
 *
 * @return struct lstm_pair*
 *   The pair, which lstm_pair_destroy() frees; otherwise NULL, when the path is NULL, the file
 *   can't be read, isn't a whole pair or is the file of one model, when its two models break a rule
 *   of lstm_pair_create(), or when the memory is missing.
 */
struct lstm_pair* lstm_pair_open(const char *filepath);

/**
 * Free a pair and both of its models.
 *
 * @param struct lstm_pair *pair
 *   The pair, or NULL to do nothing.
 */
void lstm_pair_destroy(struct lstm_pair *pair);

#endif // LSTM_H
