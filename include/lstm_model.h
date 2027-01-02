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
 * @file lstm_model.h
 * @brief Long short-term memory (LSTM): a model that reads a sequence step by step, keeps a memory
 *   of it, and learns from its mistakes.
 *
 * A program creates a model, trains it with examples, and asks it:
 *
 *   struct prng prng = prng_start(1);
 *   struct lstm_model_options options = {
 *     .input_size = 2,
 *     .states_size = 16,
 *     .output_size = 1,
 *     .output = LSTM_OUTPUT_YES_NO,
 *     .learning_rate = 4.0,
 *     .gradient_limit = 1.0,
 *   };
 *   struct lstm_model *model = NULL;
 *   enum lstm_status status = lstm_model_create(&options, prng_uniform, &prng, &model);
 *   ...
 *   status = lstm_model_train(model, examples, example_count, &loss);
 *   ...
 *   struct matrix *output = NULL;
 *   status = lstm_model_predict(model, input, &output);
 *   ...
 *   matrix_destroy(&output);
 *   lstm_model_destroy(&model);
 *
 * A model is a cell of lstm_cell.h, which keeps the memory, and an output layer, which turns the
 * hidden state of a step into its output. lstm_pair.h has two cells that turn a sequence into
 * another one.
 *
 * lstm_model_train() takes plain steps of gradient descent, and is enough for a small model. For
 * AdamW, early stopping and the best epoch, libtraining trains it: lstm_model_list_parameters()
 * gives it the parameters, and lstm_model_compute_gradient() their gradient for one example.
 *
 * After a refusal every weight is as it was. The library draws no random number of its own and
 * reads no clock, so the same input gives the same result bit for bit.
 *
 * A model works in memory of its own, also when it predicts. So two threads must not use the same
 * model at the same time. Two models share nothing.
 */

#ifndef LSTM_MODEL_H
#define LSTM_MODEL_H

#include <stddef.h>
#include <stdio.h>
#include <matrixmath.h>
#include <parameter.h>
#include <prng.h>
#include "lstm_example.h"
#include "lstm_status_codes.h"

/**
 * What the output of a model is, which decides how it is shown and what its loss is.
 */
enum lstm_output {

  /**
   * Any numbers. The loss is the mean squared error.
   */
  LSTM_OUTPUT_NUMBER = 0,

  /**
   * Each output is the probability of a yes: a sigmoid, with the binary cross-entropy as the loss.
   */
  LSTM_OUTPUT_YES_NO = 1,

  /**
   * The outputs are the probabilities of the classes, and add up to 1: a softmax, with the
   * cross-entropy as the loss. A single class always has the probability 1, so there is nothing to
   * learn: a yes or no needs one output of the kind above, or two classes.
   */
  LSTM_OUTPUT_CLASS = 2,
};

/**
 * What a model is like.
 */
struct lstm_model_options {

  /**
   * How many numbers each step of a sequence has, at least 1.
   *
   * @var size_t input_size.
   */
  size_t input_size;

  /**
   * How many numbers the model remembers from step to step, at least 1. More of them learn harder
   * tasks, and take longer.
   *
   * @var size_t states_size.
   */
  size_t states_size;

  /**
   * How many numbers the output of a step has, at least 1.
   *
   * @var size_t output_size.
   */
  size_t output_size;

  /**
   * What the output is.
   *
   * @var enum lstm_output output.
   */
  enum lstm_output output;

  /**
   * How far one step of lstm_model_train() follows the gradient: finite, and not negative. Only
   * that function uses it, and refuses 0. So a model that libtraining trains can leave it out.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The largest length of the gradient in lstm_model_train(), over all weights and biases together.
   * A longer one is made shorter, and keeps its direction. So one unlucky example can't undo a
   * training. It is above 0, or PARAMETER_NO_LIMIT. As for the learning rate, a model that
   * libtraining trains can leave it out.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;
};

/**
 * A model. lstm_model_create() and lstm_model_open() make one, and lstm_model_destroy() frees it.
 */
struct lstm_model;

/**
 * Create a model with random weights.
 *
 * The weights of a layer are uniform in [-r, r), with r = sqrt(6 / (inputs + outputs)) of this
 * layer. This is formula 16 of Glorot and Bengio. The bias of the forget gate is 1, so the model
 * remembers before it has learned anything, as Jozefowicz, Zaremba and Sutskever advise. All other
 * biases are 0.
 *
 * @param const struct lstm_model_options *options
 *   What the model is like.
 * @param prng_uniform_function uniform
 *   The generator of the program, which gives numbers of 0 or more and less than 1. prng_uniform()
 *   of libprng is one. It is called once for each weight, and only when everything else has worked:
 *   first for the forget gate, then for the input gate, the candidate, the output gate and the
 *   output.
 * @param void *context
 *   What the generator gets. It may be NULL when the generator needs nothing.
 * @param struct lstm_model **model_out
 *   Receives the model, which lstm_model_destroy() frees, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, or why there is no model: LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, LSTM_NO_MEMORY, or
 *   LSTM_CALLBACK_FAILED.
 *
 * @see https://proceedings.mlr.press/v9/glorot10a.html
 *   Glorot, X. and Bengio, Y. (2010). Understanding the difficulty of training deep feedforward
 *   neural networks. Proceedings of Machine Learning Research, 9, 249-256.
 * @see https://proceedings.mlr.press/v37/jozefowicz15.html
 *   Jozefowicz, R., Zaremba, W. and Sutskever, I. (2015). An Empirical Exploration of Recurrent
 *   Network Architectures. Proceedings of Machine Learning Research, 37, 2342-2350.
 */
enum lstm_status lstm_model_create(const struct lstm_model_options *options, prng_uniform_function uniform, void *context, struct lstm_model **model_out);

/**
 * Free a model, and set the pointer of the program to NULL.
 *
 * @param struct lstm_model **model
 *   The address of the pointer. NULL is allowed, and so is a pointer that is NULL: nothing happens
 *   then.
 */
void lstm_model_destroy(struct lstm_model **model);

/**
 * Give the options of a model, as they are now.
 *
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return struct lstm_model_options
 *   The options: those that it was created with, but for a learning rate that has changed. All
 *   sizes are 0 without a model, and no model can have those.
 */
struct lstm_model_options lstm_model_options(const struct lstm_model *model);

/**
 * Change the learning rate, such as to a lower one when the loss doesn't fall any more. The next
 * lstm_model_train() uses it, and lstm_model_save() writes it.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param double learning_rate
 *   How far one step follows the gradient: above 0, and finite.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_BAD_ARGUMENT. The model is then as it was.
 */
enum lstm_status lstm_model_set_learning_rate(struct lstm_model *model, double learning_rate);

/**
 * Take one step of gradient descent with some examples, against the gradient of their mean loss.
 *
 * The gradient goes back through every step of a sequence, which is called backpropagation through
 * time. Each example counts as much as the others, however long it is. A training is many of these
 * calls, each of them with other examples.
 *
 * @param struct lstm_model *model
 *   The model. It takes memory for a sequence that is longer than all before it, and for no other.
 * @param const struct lstm_example *examples
 *   The examples. All of them are looked at before the first one runs.
 * @param size_t example_count
 *   How many there are, at least 1.
 * @param double *loss_out
 *   Receives the mean loss before the step. After a refusal it is as it was. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or why no weight has changed:
 *
 *   - LSTM_BAD_ARGUMENT, also for a model whose learning rate or limit is 0.
 *   - LSTM_TOO_LARGE for more examples than an array can have, such as a number that went below 0.
 *   - LSTM_NOT_FINITE for a number in an example.
 *   - LSTM_NO_PROBABILITY for an expected output. The probabilities of the classes of a step may
 *     miss 1 together by 1e-9: 0.7 + 0.2 + 0.1 isn't exactly 1.
 *   - LSTM_RESULT_NOT_FINITE when the training runs away.
 *   - LSTM_NO_MEMORY.
 *
 * @see https://proceedings.mlr.press/v28/pascanu13.html
 *   Pascanu, R., Mikolov, T. and Bengio, Y. (2013). On the difficulty of training recurrent neural
 *   networks. Algorithm 1, the limit of the gradient.
 */
enum lstm_status lstm_model_train(struct lstm_model *model, const struct lstm_example *examples, size_t example_count, double *loss_out);

/**
 * Measure how well a model does on some examples, and change no weight.
 *
 * With examples that the training never sees, it says what the model has learned and what it only
 * knows by heart.
 *
 * @param struct lstm_model *model
 *   The model, as for lstm_model_train(). Its learning rate and its limit may be 0.
 * @param const struct lstm_example *examples
 *   The examples.
 * @param size_t example_count
 *   How many there are, at least 1.
 * @param struct lstm_measure *measure_out
 *   Receives the mean loss, the same that lstm_model_train() would give for these examples, and the
 *   share of right answers. After a refusal it is as it was.
 *
 * @return enum lstm_status
 *   LSTM_OK, or a refusal of lstm_model_train().
 */
enum lstm_status lstm_model_measure(struct lstm_model *model, const struct lstm_example *examples, size_t example_count, struct lstm_measure *measure_out);

/**
 * Run a sequence through a model. No weight changes, and the model remembers nothing of it, so the
 * same sequence gives the same output again.
 *
 * @param struct lstm_model *model
 *   The model. It takes memory for a sequence that is longer than all before it.
 * @param const struct matrix *input
 *   The sequence: a row for each step with input_size finite numbers.
 * @param struct matrix **output_out
 *   Receives the output, a row with output_size numbers for each step: numbers, the probabilities
 *   of a yes, or the probabilities of the classes. matrix_destroy() frees it. It is NULL after a
 *   refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE for the input, LSTM_RESULT_NOT_FINITE for the
 *   output, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_model_predict(struct lstm_model *model, const struct matrix *input, struct matrix **output_out);

/**
 * List the weights and the biases of a model, each with its gradient. An optimizer changes the ones
 * by the others.
 *
 * They are "cell, forget gate, weight", "cell, forget gate, bias" and so on, in the order of
 * lstm_cell_list_parameters(), and then "output, weight" and "output, bias".
 *
 * @param struct lstm_model *model
 *   The model. It isn't const, because whoever has the list can change its values.
 * @param struct parameter_block *blocks_out
 *   Receives the blocks. NULL, with the room 0, asks only how many there are.
 * @param size_t room
 *   How many blocks the array has room for.
 *
 * @return size_t
 *   How many blocks the list has: 10. It is 0, and the array stays as it is, without a model and
 *   for an array that is too small.
 */
size_t lstm_model_list_parameters(struct lstm_model *model, struct parameter_block *blocks_out, size_t room);

/**
 * Calculate the loss of one example and its gradient, and change no weight. Afterwards the gradient
 * stands in the blocks of lstm_model_list_parameters().
 *
 * This is the function for a training with libtraining. Its callback for an example calls it, and
 * says that the gradient belongs to 1 loss. Its callback for the loss calls lstm_model_measure().
 *
 * @param struct lstm_model *model
 *   The model. Its gradient from before is lost.
 * @param const struct lstm_example *example
 *   The example.
 * @param double *loss_out
 *   Receives the loss, the mean over the rows of the expected output. After a refusal it is as it
 *   was. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or a refusal of lstm_model_train(). The learning rate and the limit of the model may
 *   be 0, because neither of them is used here.
 */
enum lstm_status lstm_model_compute_gradient(struct lstm_model *model, const struct lstm_example *example, double *loss_out);

/**
 * Write a model as text, for a reader: its options without the limit, and the weights and the bias
 * of each layer. lstm_model_save() writes the one that can be opened again.
 *
 * @param const struct lstm_model *model
 *   The model.
 * @param FILE *stream
 *   The stream, such as stdout.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, or LSTM_WRITE_FAILED when the stream doesn't take the text. A part
 *   of it can be there then.
 */
enum lstm_status lstm_model_write_text(const struct lstm_model *model, FILE *stream);

/**
 * Save a model into a file: its options, its weights and its biases.
 *
 * The file is JSON. Every number has as many digits as it needs to be read back exactly, so the
 * opened model predicts and learns bit for bit as this one. The file gets its name only when it is
 * complete and on the disk. So a program that is stopped in the middle, or a full disk, leaves an
 * earlier file as it was.
 *
 * A gradient_limit of 0 stands for no limit in the file. So a model that left its limit out comes
 * back with PARAMETER_NO_LIMIT.
 *
 * @param const struct lstm_model *model
 *   The model.
 * @param const char *path
 *   The path of the file. A file that is there is replaced.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK when the file is on the disk. LSTM_NAME_NOT_SYNCED when it is written and has its name,
 *   and only the folder can't be written to the disk. After every other answer an earlier file is
 *   as it was: LSTM_BAD_ARGUMENT, LSTM_RESULT_NOT_FINITE for a weight that isn't finite,
 *   LSTM_WRITE_FAILED, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_model_save(const struct lstm_model *model, const char *path, struct lstm_error *error);

/**
 * Open a model that lstm_model_save() wrote, also one of an earlier version of this library.
 *
 * @param const char *path
 *   The path of the file.
 * @param size_t max_length
 *   The largest number of bytes that the file may have. LSTM_NO_LIMIT takes every file, and 0 is
 *   refused.
 * @param struct lstm_model **model_out
 *   Receives the model, which lstm_model_destroy() frees, or NULL after a refusal.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or why there is no model:
 *
 *   - LSTM_READ_FAILED when the system refuses, such as for a file that isn't there.
 *   - LSTM_WRONG_FORM when the file isn't a whole model: when it is cut short, has another format,
 *     misses a member or has one that is unknown, or when its sizes don't fit its numbers. It is
 *     also the answer for the file of a pair.
 *   - LSTM_TOO_LARGE for a file above the limit.
 *   - LSTM_BAD_ARGUMENT, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_model_open(const char *path, size_t max_length, struct lstm_model **model_out, struct lstm_error *error);

#endif // LSTM_MODEL_H
