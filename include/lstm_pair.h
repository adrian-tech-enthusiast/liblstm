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
 * @file lstm_pair.h
 * @brief The encoder-decoder: a pair of LSTM cells that turns a sequence into another one, which
 *   may have another length, such as the question 12+30 into its answer 42.
 *
 * The encoder reads the question. The decoder starts from the two states that the encoder has after
 * it, and nothing else goes from one to the other. At each step the decoder gives the probabilities
 * of the next class, and it reads the class of the step before.
 *
 *   struct lstm_pair *pair = NULL;
 *   enum lstm_status status = lstm_pair_create(&options, prng_uniform, &prng, &pair);
 *   ...
 *   status = lstm_pair_train(pair, examples, example_count, &loss);
 *   ...
 *   struct matrix *answer = NULL;
 *   status = lstm_pair_predict(pair, step_count, question, &answer);
 *   ...
 *   matrix_destroy(&answer);
 *   lstm_pair_destroy(&pair);
 *
 * What lstm_model.h says about refusals, about the same results again and about threads holds for a
 * pair too, and each function does what the one of a model with the same name does.
 *
 * @see https://arxiv.org/abs/1409.3215
 *   Sutskever, I., Vinyals, O. and Le, Q. V. (2014). Sequence to Sequence Learning with Neural
 *   Networks.
 */

#ifndef LSTM_PAIR_H
#define LSTM_PAIR_H

#include <stddef.h>
#include <stdio.h>
#include <matrixmath.h>
#include <parameter.h>
#include <prng.h>
#include "lstm_example.h"
#include "lstm_status_codes.h"

/**
 * How far one step of lstm_pair_train() follows the gradient, for each of the two cells: finite,
 * and not negative. They have names, because two numbers side by side could change places.
 */
struct lstm_pair_rates {

  /**
   * The learning rate of the encoder.
   *
   * @var double encoder.
   */
  double encoder;

  /**
   * The learning rate of the decoder and of its output.
   *
   * @var double decoder.
   */
  double decoder;
};

/**
 * What a pair is like.
 */
struct lstm_pair_options {

  /**
   * How many numbers each step of a question has, at least 1.
   *
   * @var size_t input_size.
   */
  size_t input_size;

  /**
   * How many numbers each of the two cells remembers from step to step, at least 1. All that the
   * decoder knows about the question has to fit into them.
   *
   * @var size_t states_size.
   */
  size_t states_size;

  /**
   * How many classes each step of an answer chooses from, at least 1. A decoder that shall say
   * where its answer ends needs a class for the end.
   *
   * @var size_t class_count.
   */
  size_t class_count;

  /**
   * The learning rates. Only lstm_pair_train() uses them, and refuses it when both are 0. So a pair
   * that libtraining trains can leave them out.
   *
   * @var struct lstm_pair_rates learning_rates.
   */
  struct lstm_pair_rates learning_rates;

  /**
   * The largest length of the gradient in lstm_pair_train(), over all weights and biases of both
   * cells together. It is above 0, or PARAMETER_NO_LIMIT. A pair that libtraining trains can leave
   * it out.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;
};

/**
 * A pair. lstm_pair_create() and lstm_pair_open() make one, and lstm_pair_destroy() frees it.
 */
struct lstm_pair;

/**
 * Create a pair with random weights. They are drawn as lstm_model_create() draws them.
 *
 * @param const struct lstm_pair_options *options
 *   What the pair is like.
 * @param prng_uniform_function uniform
 *   The generator of the program, as for lstm_model_create(). It gives the weights of the encoder
 *   first, then those of the decoder, and then those of its output.
 * @param void *context
 *   What the generator gets. It may be NULL when the generator needs nothing.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, which lstm_pair_destroy() frees, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, or why there is no pair: LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, LSTM_NO_MEMORY, or
 *   LSTM_CALLBACK_FAILED.
 */
enum lstm_status lstm_pair_create(const struct lstm_pair_options *options, prng_uniform_function uniform, void *context, struct lstm_pair **pair_out);

/**
 * Free a pair, and set the pointer of the program to NULL.
 *
 * @param struct lstm_pair **pair
 *   The address of the pointer. NULL is allowed, and so is a pointer that is NULL: nothing happens
 *   then.
 */
void lstm_pair_destroy(struct lstm_pair **pair);

/**
 * Give the options of a pair, as they are now.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 *
 * @return struct lstm_pair_options
 *   The options: those that it was created with, but for learning rates that have changed. All
 *   sizes are 0 without a pair, and no pair can have those.
 */
struct lstm_pair_options lstm_pair_options(const struct lstm_pair *pair);

/**
 * Change the learning rates. The next lstm_pair_train() uses them, and lstm_pair_save() writes
 * them.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct lstm_pair_rates *rates
 *   The new rates: finite, not negative, and not both 0. With one of 0, only the other cell learns.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_BAD_ARGUMENT. Both rates are then as they were.
 */
enum lstm_status lstm_pair_set_learning_rates(struct lstm_pair *pair, const struct lstm_pair_rates *rates);

/**
 * Take one step of gradient descent with some questions and their answers, against the gradient of
 * their mean loss.
 *
 * At its first step the decoder reads zeros, and then the row of the right answer for the step
 * before, whatever it has said itself. The gradient goes back through the decoder, and from its
 * first states through the encoder.
 *
 * @param struct lstm_pair *pair
 *   The pair. It takes memory for a sequence that is longer than all before it, and for no other.
 * @param const struct lstm_example *examples
 *   The questions, a row for each step with input_size columns, and the answers, a row for each
 *   step with class_count columns. A row of an answer has a 1 for the right class and zeros, or a
 *   share for each of several classes. When the pair predicts, it always reads a single class, so
 *   with shares it trains with inputs that it never gets there.
 * @param size_t example_count
 *   How many there are, at least 1.
 * @param double *loss_out
 *   Receives the mean loss before the step. After a refusal it is as it was. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or why no weight has changed, as for lstm_model_train(). LSTM_BAD_ARGUMENT is also the
 *   answer for a pair whose limit is 0, or whose two learning rates are.
 */
enum lstm_status lstm_pair_train(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count, double *loss_out);

/**
 * Measure how well a pair does on some questions, and change no weight.
 *
 * The decoder reads the right answer of the step before, as in the training. So a mistake at one
 * step doesn't spoil the next ones, and the share is not that of whole answers. For those, compare
 * what lstm_pair_predict() gives.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct lstm_example *examples
 *   The questions and their answers, as for lstm_pair_train().
 * @param size_t example_count
 *   How many there are, at least 1.
 * @param struct lstm_measure *measure_out
 *   Receives the mean loss, the same that lstm_pair_train() would give for these examples, and the
 *   share of right classes. After a refusal it is as it was.
 *
 * @return enum lstm_status
 *   LSTM_OK, or a refusal of lstm_pair_train(). The learning rates and the limit may be 0.
 */
enum lstm_status lstm_pair_measure(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count, struct lstm_measure *measure_out);

/**
 * Answer a question. No weight changes, so the same question gets the same answer again.
 *
 * At each step the decoder reads the likeliest class of the step before, the first one when several
 * are equally likely. lstm_matrix_to_classes() of lstm_classes.h gives the same classes.
 *
 * @param struct lstm_pair *pair
 *   The pair. It takes memory for a sequence that is longer than all before it.
 * @param size_t step_count
 *   How many steps the answer has, at least 1.
 * @param const struct matrix *question
 *   The question: a row for each step with input_size finite numbers.
 * @param struct matrix **answer_out
 *   Receives the answer, a row with the probabilities of the classes for each step.
 *   matrix_destroy() frees it. It is NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE for the question, LSTM_RESULT_NOT_FINITE for the
 *   answer, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_pair_predict(struct lstm_pair *pair, size_t step_count, const struct matrix *question, struct matrix **answer_out);

/**
 * List the weights and the biases of a pair, each with its gradient, as
 * lstm_model_list_parameters() does.
 *
 * They are "encoder, forget gate, weight" and so on, the same of the "decoder", and then "output,
 * weight" and "output, bias".
 *
 * @param struct lstm_pair *pair
 *   The pair. It isn't const, because whoever has the list can change its values.
 * @param struct parameter_block *blocks_out
 *   Receives the blocks. NULL, with the room 0, asks only how many there are.
 * @param size_t room
 *   How many blocks the array has room for.
 *
 * @return size_t
 *   How many blocks the list has: 18. It is 0, and the array stays as it is, without a pair and
 *   for an array that is too small.
 */
size_t lstm_pair_list_parameters(struct lstm_pair *pair, struct parameter_block *blocks_out, size_t room);

/**
 * Calculate the loss of one question with its answer, and the gradient of it, and change no weight.
 * Afterwards the gradient stands in the blocks of lstm_pair_list_parameters(), for a training with
 * libtraining.
 *
 * @param struct lstm_pair *pair
 *   The pair. Its gradient from before is lost.
 * @param const struct lstm_example *example
 *   The question and its answer, as for lstm_pair_train().
 * @param double *loss_out
 *   Receives the loss, the mean over the steps of the answer. After a refusal it is as it was. It
 *   may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or a refusal of lstm_pair_train(). The learning rates and the limit may be 0.
 */
enum lstm_status lstm_pair_compute_gradient(struct lstm_pair *pair, const struct lstm_example *example, double *loss_out);

/**
 * Write a pair as text, for a reader, as lstm_model_write_text() does.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 * @param FILE *stream
 *   The stream, such as stdout.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, or LSTM_WRITE_FAILED when the stream doesn't take the text. A part
 *   of it can be there then.
 */
enum lstm_status lstm_pair_write_text(const struct lstm_pair *pair, FILE *stream);

/**
 * Save a pair into one file, as lstm_model_save() does. lstm_pair_open() makes the same pair of it
 * again, bit for bit, so its training can go on.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 * @param const char *path
 *   The path of the file. A file that is there is replaced.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or another answer of lstm_model_save().
 */
enum lstm_status lstm_pair_save(const struct lstm_pair *pair, const char *path, struct lstm_error *error);

/**
 * Open a pair that lstm_pair_save() wrote, also one of an earlier version of this library.
 *
 * @param const char *path
 *   The path of the file.
 * @param size_t max_length
 *   The largest number of bytes that the file may have. LSTM_NO_LIMIT takes every file, and 0 is
 *   refused.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, which lstm_pair_destroy() frees, or NULL after a refusal.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal. It may be NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, or a refusal of lstm_model_open(). LSTM_WRONG_FORM is also the answer for the file of
 *   a model.
 */
enum lstm_status lstm_pair_open(const char *path, size_t max_length, struct lstm_pair **pair_out, struct lstm_error *error);

#endif // LSTM_PAIR_H
