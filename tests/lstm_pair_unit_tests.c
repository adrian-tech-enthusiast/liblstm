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
 * @file lstm_pair_unit_tests.c
 * @brief The tests of the encoder-decoder: its answers, its gradient, its update, and what it
 *   refuses.
 */

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_cell_parameters.h"
#include "../src/lstm_model.h"
#include "../src/lstm_pair.h"
#include "lstm_pair_unit_tests.h"
#include "test_log.h"
#include "test_sequence.h"

/**
 * The sizes of the pairs here.
 */
#define INPUT_SIZE 2
#define STATES_SIZE 2
#define CLASS_COUNT 3

/**
 * How many questions an update has here.
 */
#define QUESTION_COUNT 2

/**
 * The steps of the longest question and of the longest answer.
 */
#define MOST_READ 3
#define MOST_WRITTEN 4

/**
 * How many weights and biases both models have together: 43 and 57.
 */
#define WEIGHT_COUNT 100

/**
 * The seed of the first weights.
 */
#define PAIR_SEED 12

/**
 * How far a result may be from the one of the second program.
 */
#define TOLERANCE 1e-14

/**
 * How far a weight is moved to measure the slope of the loss, and how far the slope may be from the
 * gradient.
 */
#define SLOPE_STEP 1e-4
#define SLOPE_TOLERANCE 1e-9

/**
 * What loss_out holds before a training that is refused.
 */
#define UNTOUCHED_LOSS 123.0

/**
 * More rounds than any job here has requests for memory.
 */
#define MOST_ROUNDS 1000

/**
 * The weights and biases of the encoder, in the order of the struct.
 *
 * The loss and the answer below come from the second program that lstm_gradient_unit_tests.c
 * describes: it runs the encoder over a question, and the decoder from the encoder's last states
 * over the answer. The decoder reads zeros first, and then the right class of the step before for
 * the loss, or its own likeliest class for the answer.
 */
static const double encoder_weights[] = {
  -0.53, -0.84, -0.45, -0.24, 0.43, -0.88, -0.75, -0.68,
  0.75, -0.29,
  -0.85, 0.38, -0.35, 0.51, -0.28, 0.13, 0.49, -0.43,
  -0.09, 0.65,
  0.77, -0.14, -0.63, 0.22, 0.26, 0.56, -0.81, 0.68,
  0.09, 0.19,
  -0.87, 0.23, -0.57, 0.67, -0.89, 0.08, -0.79, 0.83,
  0.31, 0.03,
  -0.26, 0.28,
  0.71,
};

/**
 * The weights and biases of the decoder.
 */
static const double decoder_weights[] = {
  -2.12, -3.36, -1.8, -0.96, 1.72, -3.52, -3.0, -2.72, 3.0, -1.16,
  -3.4, 1.52,
  -1.4, 2.04, -1.12, 0.52, 1.96, -1.72, -0.36, 2.6, 3.08, -0.56,
  -2.52, 0.88,
  1.04, 2.24, -3.24, 2.72, 0.36, 0.76, -3.48, 0.92, -2.28, 2.68,
  -3.56, 0.32,
  -3.16, 3.32, 1.24, 0.12, -1.04, 1.12, 2.84, -2.36, 2.08, 2.8,
  0.96, 1.64,
  3.12, 3.36, -2.08, 0.56, -1.36, -1.28,
  -0.68, 0.2, -0.44,
};

/**
 * The loss of both questions with these weights, the mean of the two.
 */
static const double known_loss = 2.498447532148112;

/**
 * The answer to the first question: four steps, each with the probabilities of three classes. The
 * likeliest ones are 0, 1, 2 and 1.
 */
static const double greedy_answer[] = {
  0.4924685775233023, 0.4306525833209736, 0.0768788391557241,
  0.35609446875011375, 0.47583601495113587, 0.16806951629875042,
  0.006851366829143222, 0.4948631263915396, 0.49828550677931716,
  0.22039998505975147, 0.5193962503109222, 0.2602037646293264,
};

/**
 * The first question, a row for each step. The second one has only its first step.
 */
static const double question[MOST_READ * INPUT_SIZE] = {0.5, -1.0, 1.5, 0.25, -0.75, 2.0};

/**
 * The right answers: the classes 1 and 0, and the classes 2, 2, 1 and 0.
 */
static const double short_answer[2 * CLASS_COUNT] = {0.0, 1.0, 0.0, 1.0, 0.0, 0.0};
static const double long_answer[MOST_WRITTEN * CLASS_COUNT] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0};

/**
 * A pair with the known weights, and the questions with their answers.
 */
struct pair_scene {

  /**
   * The pair.
   *
   * @var struct lstm_pair *pair.
   */
  struct lstm_pair *pair;

  /**
   * The questions.
   *
   * @var struct matrix *inputs[QUESTION_COUNT].
   */
  struct matrix *inputs[QUESTION_COUNT];

  /**
   * The answers.
   *
   * @var struct matrix *expected[QUESTION_COUNT].
   */
  struct matrix *expected[QUESTION_COUNT];
};

/**
 * Give the options of the encoder that every test begins with.
 *
 * @return struct lstm_model_options
 *   The options.
 */
static struct lstm_model_options get_encoder_options(void) {
  struct lstm_model_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.0, .gradient_limit = 0.0};
  return options;
}

/**
 * Give the options of the decoder that every test begins with.
 *
 * @return struct lstm_model_options
 *   The options.
 */
static struct lstm_model_options get_decoder_options(void) {
  struct lstm_model_options options = {.input_size = CLASS_COUNT, .states_size = STATES_SIZE, .output_size = CLASS_COUNT, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.0, .gradient_limit = 0.0};
  return options;
}

/**
 * Give the place of one weight or bias of a pair.
 *
 * @param struct lstm_cell_trainable_params *encoder
 *   The encoder's weights and biases, or its gradient.
 * @param struct lstm_cell_trainable_params *decoder
 *   The decoder's.
 * @param size_t position
 *   Which one, counted from 0 through both models.
 *
 * @return double*
 *   The place; NULL behind the last one.
 */
static double* find_weight(struct lstm_cell_trainable_params *encoder, struct lstm_cell_trainable_params *decoder, size_t position) {
  size_t first = 0;
  for (int index = 0; index < 2 * LSTM_LIST_COUNT; index++) {
    const struct lstm_cell_trainable_params *params = (index < LSTM_LIST_COUNT) ? encoder : decoder;
    struct lstm_number_list block = lstm_internal_parameters_list(params, index % LSTM_LIST_COUNT);
    if (position - first < block.count) {
      return &block.values[position - first];
    }
    first += block.count;
  }
  return NULL;
}

/**
 * Copy the weights and biases of a pair, or its gradient, into a list.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 * @param int is_gradient
 *   1 for the gradient; 0 for the weights and biases.
 * @param double *list
 *   Where they are written, WEIGHT_COUNT numbers.
 */
static void copy_weights(const struct lstm_pair *pair, int is_gradient, double *list) {
  const struct lstm_cell *encoder = pair->encoder->cell;
  const struct lstm_cell *decoder = pair->decoder->cell;
  for (size_t i = 0; i < WEIGHT_COUNT; i++) {
    const double *place = (is_gradient != 0) ? find_weight(encoder->gradients, decoder->gradients, i) : find_weight(encoder->params, decoder->params, i);
    list[i] = (place == NULL) ? (double)NAN : *place;
  }
}

/**
 * Count the weights and biases of a pair that aren't what they were.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 * @param const double *before
 *   What they were, WEIGHT_COUNT numbers.
 *
 * @return int
 *   How many are different.
 */
static int count_changed_weights(const struct lstm_pair *pair, const double *before) {
  double after[WEIGHT_COUNT];
  copy_weights(pair, 0, after);
  int changed_count = 0;
  for (size_t i = 0; i < WEIGHT_COUNT; i++) {
    changed_count += (after[i] == before[i]) ? 0 : 1;
  }
  return changed_count;
}

/**
 * Give a pair the known weights.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 */
static void set_known_weights(struct lstm_pair *pair) {
  size_t encoder_count = sizeof(encoder_weights) / sizeof(encoder_weights[0]);
  for (size_t i = 0; i < WEIGHT_COUNT; i++) {
    double *place = find_weight(pair->encoder->cell->params, pair->decoder->cell->params, i);
    if (place != NULL) {
      *place = (i < encoder_count) ? encoder_weights[i] : decoder_weights[i - encoder_count];
    }
  }
}

/**
 * How many pairs were refused after their generator had given a number.
 */
static int failed_draw_count = 0;

/**
 * Create a pair with weights from a fixed seed.
 *
 * @param const struct lstm_model_options *encoder
 *   The encoder's options.
 * @param const struct lstm_model_options *decoder
 *   The decoder's options.
 *
 * @return struct lstm_pair*
 *   The pair; otherwise NULL.
 */
static struct lstm_pair* create_pair(const struct lstm_model_options *encoder, const struct lstm_model_options *decoder) {
  // The generator needs no memory, so every request is the library's.
  struct test_generator generator = {.seed = PAIR_SEED, .given_count = 0};
  struct lstm_pair *pair = lstm_pair_create(encoder, decoder, test_generator_next, &generator);
  if (pair == NULL && generator.given_count != 0) {
    (void)unit_test_report("a refused pair", 0, "it draws no number, so that the program's next ones stay the same");
    failed_draw_count++;
  }
  return pair;
}

/**
 * Free a scene.
 *
 * @param struct pair_scene *scene
 *   The scene.
 */
static void free_scene(struct pair_scene *scene) {
  lstm_pair_destroy(scene->pair);
  for (int i = 0; i < QUESTION_COUNT; i++) {
    matrix_destroy(scene->inputs[i]);
    matrix_destroy(scene->expected[i]);
  }
}

/**
 * Create a scene.
 *
 * @param struct pair_scene *scene
 *   Where it is written.
 * @param double encoder_rate
 *   The encoder's learning rate.
 * @param double decoder_rate
 *   The decoder's learning rate.
 * @param double gradient_limit
 *   The gradient limit.
 *
 * @return int
 *   0 on success; otherwise 1. free_scene() frees it in both cases.
 */
static int create_scene(struct pair_scene *scene, double encoder_rate, double decoder_rate, double gradient_limit) {
  struct lstm_model_options encoder = get_encoder_options();
  struct lstm_model_options decoder = get_decoder_options();
  encoder.learning_rate = encoder_rate;
  decoder.learning_rate = decoder_rate;
  encoder.gradient_limit = gradient_limit;
  decoder.gradient_limit = gradient_limit;
  scene->pair = create_pair(&encoder, &decoder);
  scene->inputs[0] = matrix_from_array(question, MOST_READ, INPUT_SIZE);
  scene->inputs[1] = matrix_from_array(question, 1, INPUT_SIZE);
  scene->expected[0] = matrix_from_array(short_answer, 2, CLASS_COUNT);
  scene->expected[1] = matrix_from_array(long_answer, MOST_WRITTEN, CLASS_COUNT);
  int missing_count = 0;
  for (int i = 0; i < QUESTION_COUNT; i++) {
    missing_count += (scene->inputs[i] == NULL || scene->expected[i] == NULL) ? 1 : 0;
  }
  if (scene->pair == NULL || missing_count > 0) {
    (void)unit_test_report("a pair", 0, "it can be created");
    return 1;
  }
  set_known_weights(scene->pair);
  return 0;
}

/**
 * Check the loss and the answer against the second program, and that asking changes nothing.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_values(void) {
  struct pair_scene scene;
  if (create_scene(&scene, 0.0, 0.0, 0.0) != 0) {
    free_scene(&scene);
    return 1;
  }
  double before[WEIGHT_COUNT];
  copy_weights(scene.pair, 0, before);
  double gradients[2][WEIGHT_COUNT];
  int failures = 0;

  // The second round comes after a longer question and a shorter answer.
  static const char *const answer_names[] = {"the answer of a pair", "the answer of a pair after a training"};
  static const char *const loss_names[] = {"the loss of a pair", "the loss of a pair in the second round"};
  for (int round = 0; round < 2; round++) {
    struct matrix *answer = lstm_pair_predict(scene.pair, scene.inputs[0], MOST_WRITTEN);
    failures += unit_test_report(answer_names[round], answer != NULL && answer->rows == MOST_WRITTEN && answer->columns == CLASS_COUNT, "it has a row for each step");
    if (answer != NULL) {
      failures += unit_test_array(answer_names[round], answer->items, greedy_answer, (size_t)MOST_WRITTEN * CLASS_COUNT, TOLERANCE);
    }
    matrix_destroy(answer);
    double loss = 0.0;
    int status = lstm_pair_train(scene.pair, scene.inputs, scene.expected, QUESTION_COUNT, &loss);
    failures += unit_test_report(loss_names[round], status == 0, "the training works");
    failures += unit_test_value(loss_names[round], loss, known_loss, TOLERANCE);
    copy_weights(scene.pair, 1, gradients[round]);
  }
  failures += unit_test_identical("the gradient of the same training again", gradients[1], gradients[0], WEIGHT_COUNT);

  // One step is the beginning of the same answer.
  struct matrix *answer = lstm_pair_predict(scene.pair, scene.inputs[0], 1);
  int is_same = answer != NULL && answer->rows == 1;
  failures += unit_test_report("an answer of one step", is_same, "it has one row");
  if (is_same != 0) {
    failures += unit_test_array("an answer of one step", answer->items, greedy_answer, CLASS_COUNT, TOLERANCE);
  }
  matrix_destroy(answer);
  double after[WEIGHT_COUNT];
  copy_weights(scene.pair, 0, after);
  failures += unit_test_identical("the weights after answers, and trainings with a learning rate of 0", after, before, WEIGHT_COUNT);
  free_scene(&scene);
  return failures;
}

/**
 * A pair with its questions, and the weights that move while the slopes of its loss are measured.
 */
struct slope_place {

  /**
   * The pair. Its learning rates are 0, so that a training changes no weight.
   *
   * @var const struct pair_scene *scene.
   */
  const struct pair_scene *scene;

  /**
   * The weights of both models, in one row.
   *
   * @var double weights[WEIGHT_COUNT].
   */
  double weights[WEIGHT_COUNT];
};

/**
 * Give the pair the weights as they stand now, and calculate its loss.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss, or NAN when the training is refused.
 */
static double calculate_loss(void *context) {
  const struct slope_place *place = context;
  const struct pair_scene *scene = place->scene;
  for (size_t i = 0; i < WEIGHT_COUNT; i++) {
    double *weight = find_weight(scene->pair->encoder->cell->params, scene->pair->decoder->cell->params, i);
    if (weight == NULL) {
      return NAN;
    }
    *weight = place->weights[i];
  }
  double loss = 0.0;
  int status = lstm_pair_train(scene->pair, scene->inputs, scene->expected, QUESTION_COUNT, &loss);
  return (status == 0) ? loss : (double)NAN;
}

/**
 * Check the gradient by every weight of both models against the slope of the loss.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_gradient(void) {
  struct pair_scene scene;
  if (create_scene(&scene, 0.0, 0.0, 0.0) != 0) {
    free_scene(&scene);
    return 1;
  }
  int status = lstm_pair_train(scene.pair, scene.inputs, scene.expected, QUESTION_COUNT, NULL);
  double gradient[WEIGHT_COUNT];
  copy_weights(scene.pair, 1, gradient);
  struct slope_place place = {.scene = &scene};
  copy_weights(scene.pair, 0, place.weights);
  double slopes[WEIGHT_COUNT] = {0.0};
  status += unit_test_measure_slopes(place.weights, WEIGHT_COUNT, SLOPE_STEP, calculate_loss, &place, slopes);
  int failures = unit_test_report("the gradient of a pair", status == 0, "every training works");
  failures += unit_test_array("the gradient of a pair, by finite differences", gradient, slopes, WEIGHT_COUNT, SLOPE_TOLERANCE);

  // The encoder learns too, but for its output, which nobody reads: its last three numbers.
  double largest = 0.0;
  for (size_t i = 0; i < 40; i++) {
    double size = fabs(gradient[i]);
    largest = fmax(largest, size);
  }
  int is_output_still = gradient[40] == 0.0 && gradient[41] == 0.0 && gradient[42] == 0.0;
  failures += unit_test_report("the gradient of a pair", largest > 0.01 && is_output_still != 0, "the encoder's gates have one, and its output has none");
  free_scene(&scene);
  return failures;
}

/**
 * Check one update against the one worked out here: one limit for both models, and a learning rate
 * for each.
 *
 * @param double gradient_limit
 *   The limit.
 * @param int is_limited
 *   1 when the gradient is longer; otherwise 0.
 * @param const char *name
 *   What the case is.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_update(double gradient_limit, int is_limited, const char *name) {
  struct pair_scene still;
  struct pair_scene moving;
  int status = create_scene(&still, 0.0, 0.0, 0.0);
  status += create_scene(&moving, 0.5, 0.25, gradient_limit);
  int failures = 1;
  if (status == 0 && still.pair != NULL && moving.pair != NULL) {
    // The gradient without a limit, from the pair that doesn't change.
    status = lstm_pair_train(still.pair, still.inputs, still.expected, QUESTION_COUNT, NULL);
    double gradient[WEIGHT_COUNT];
    copy_weights(still.pair, 1, gradient);
    double square_sum = 0.0;
    for (size_t i = 0; i < WEIGHT_COUNT; i++) {
      square_sum += gradient[i] * gradient[i];
    }
    double length = sqrt(square_sum);
    double factor = (is_limited != 0) ? gradient_limit / length : 1.0;
    failures = unit_test_report(name, status == 0 && (gradient_limit > 0.0 && length > gradient_limit) == is_limited, "the gradient's length fits the case");

    // The encoder has the first 43 weights.
    double expected[WEIGHT_COUNT];
    copy_weights(still.pair, 0, expected);
    for (size_t i = 0; i < WEIGHT_COUNT; i++) {
      expected[i] -= ((i < 43) ? 0.5 : 0.25) * factor * gradient[i];
    }
    status = lstm_pair_train(moving.pair, moving.inputs, moving.expected, QUESTION_COUNT, NULL);
    double weights[WEIGHT_COUNT];
    copy_weights(moving.pair, 0, weights);
    failures += unit_test_report(name, status == 0, "the training works");
    failures += unit_test_array(name, weights, expected, WEIGHT_COUNT, TOLERANCE);
  }
  free_scene(&still);
  free_scene(&moving);
  return failures;
}

/**
 * Check that the first weights are drawn for the encoder first and then for the decoder: they are
 * those of two models that are created one after the other with the same generator.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_first_weights(void) {
  const struct lstm_model_options encoder_options = get_encoder_options();
  const struct lstm_model_options decoder_options = get_decoder_options();
  struct lstm_pair *pair = create_pair(&encoder_options, &decoder_options);
  struct test_generator generator = {.seed = PAIR_SEED, .given_count = 0};
  struct lstm_model *encoder = lstm_model_create(&encoder_options, test_generator_next, &generator);
  struct lstm_model *decoder = lstm_model_create(&decoder_options, test_generator_next, &generator);
  int is_created = pair != NULL && encoder != NULL && decoder != NULL;
  int is_encoder_same = is_created != 0 && test_params_are_same(pair->encoder->cell->params, encoder->cell->params);
  int is_decoder_same = is_created != 0 && test_params_are_same(pair->decoder->cell->params, decoder->cell->params);
  int failures = unit_test_report("the first weights of the encoder", is_encoder_same, "they are drawn first");
  failures += unit_test_report("the first weights of the decoder", is_decoder_same, "they are drawn after the encoder's");
  lstm_pair_destroy(pair);
  lstm_model_destroy(encoder);
  lstm_model_destroy(decoder);
  return failures;
}

/**
 * Check that options are refused with their reason when one of them is missing, or when the two
 * models don't fit each other.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_unfit_options(void) {
  const struct lstm_model_options encoder = get_encoder_options();
  const struct lstm_model_options decoder = get_decoder_options();
  struct lstm_pair *pair = create_pair(NULL, &decoder);
  int failures = test_log_expect("a pair without an encoder", pair == NULL, "A new pair needs the options of both models");
  lstm_pair_destroy(pair);
  pair = create_pair(&encoder, NULL);
  failures += test_log_expect("a pair without a decoder", pair == NULL, "A new pair needs the options of both models");
  lstm_pair_destroy(pair);
  pair = lstm_pair_create(&encoder, &decoder, NULL, NULL);
  failures += test_log_expect("a pair without a generator", pair == NULL, "A new pair needs a generator");
  lstm_pair_destroy(pair);

  // Options that don't fit each other, in both directions.
  static const char *const state_names[] = {"a decoder with fewer states", "a decoder with more states"};
  static const char *const class_names[] = {"a decoder that reads fewer classes than it gives", "a decoder that reads more classes than it gives"};
  for (int i = 0; i < 2; i++) {
    int difference = (i == 0) ? -1 : 1;
    struct lstm_model_options unfit = get_decoder_options();
    unfit.states_size = STATES_SIZE + difference;
    pair = create_pair(&encoder, &unfit);
    failures += test_log_expect(state_names[i], pair == NULL, "The two models of a pair need the same states_size");
    lstm_pair_destroy(pair);
    unfit = get_decoder_options();
    unfit.input_size = CLASS_COUNT + difference;
    pair = create_pair(&encoder, &unfit);
    failures += test_log_expect(class_names[i], pair == NULL, "The decoder of a pair gives classes");
    lstm_pair_destroy(pair);
  }
  struct lstm_model_options limited = get_encoder_options();
  limited.gradient_limit = 1.0;
  pair = create_pair(&limited, &decoder);
  failures += test_log_expect("a limit for the encoder only", pair == NULL, "The two models of a pair need the same gradient_limit");
  lstm_pair_destroy(pair);
  struct lstm_model_options other = get_decoder_options();
  other.gradient_limit = 1.0;
  pair = create_pair(&encoder, &other);
  failures += test_log_expect("a limit for the decoder only", pair == NULL, "The two models of a pair need the same gradient_limit");
  lstm_pair_destroy(pair);
  other = get_decoder_options();
  other.output = LSTM_OUTPUT_YES_NO;
  pair = create_pair(&encoder, &other);
  failures += test_log_expect("a decoder that says yes or no", pair == NULL, "The decoder of a pair gives classes");
  lstm_pair_destroy(pair);
  return failures;
}

/**
 * Check that a pair is refused with the reason when one of its models refuses its options, or when
 * the generator gives a wrong number. No refused options have drawn a number.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_models(void) {
  const struct lstm_model_options encoder = get_encoder_options();
  const struct lstm_model_options decoder = get_decoder_options();
  struct lstm_model_options other = get_encoder_options();
  other.input_size = 0;
  struct lstm_pair *pair = create_pair(&other, &decoder);
  int failures = test_log_expect("an encoder without an input", pair == NULL, "A cell's sizes must be at least 1");
  lstm_pair_destroy(pair);
  other = get_decoder_options();
  other.learning_rate = -1.0;
  pair = create_pair(&encoder, &other);
  failures += test_log_expect("a decoder with a negative learning rate", pair == NULL, "A cell's learning rate must be");
  lstm_pair_destroy(pair);

  // The two don't have the same states either, but the number itself is wrong.
  other = get_encoder_options();
  other.states_size = 0;
  pair = create_pair(&other, &decoder);
  failures += test_log_expect("an encoder without states", pair == NULL, "A cell's sizes must be at least 1");
  lstm_pair_destroy(pair);
  failures += unit_test_report("the refused pairs", failed_draw_count == 0, "the generator gave no number for them");

  // The first number that is wrong is one of the encoder's, and then one of the decoder's.
  const double numbers[] = {0.5, 0.25, -0.5};
  struct unit_test_planned_numbers wrong = {.numbers = numbers, .count = 3, .given_count = 0};
  pair = lstm_pair_create(&encoder, &decoder, unit_test_next_number, &wrong);
  failures += test_log_expect("a pair whose generator gives a negative number", pair == NULL && wrong.given_count == 3, "The generator for the first weights");
  lstm_pair_destroy(pair);
  return failures;
}

/**
 * Check that the options of each model are looked at before the two are compared: limits that are
 * both NaN aren't different, but wrong.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_limits(void) {
  static const char *const names[] = {"a pair with an encoder's limit that isn't a number", "with a decoder's limit that isn't a number", "with two limits that aren't numbers"};
  static const double encoder_limits[] = {NAN, 0.0, NAN};
  static const double decoder_limits[] = {0.0, NAN, NAN};
  int failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    struct lstm_model_options encoder = get_encoder_options();
    struct lstm_model_options decoder = get_decoder_options();
    encoder.gradient_limit = encoder_limits[i];
    decoder.gradient_limit = decoder_limits[i];
    struct lstm_pair *pair = create_pair(&encoder, &decoder);
    failures += test_log_expect(names[i], pair == NULL, "A model's gradient limit must be");
    lstm_pair_destroy(pair);
  }
  return failures;
}

/**
 * A pair in which the gradient of one model is too large for a double, and that of the other isn't.
 */
struct infinite_gradient_case {

  /**
   * The case, for the line of the test.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The only number of the question.
   *
   * @var double input.
   */
  double input;

  /**
   * The weight of the decoder's first class. The second one has the same with a minus.
   *
   * @var double output_weight.
   */
  double output_weight;

  /**
   * The bias of the decoder's forget gate: whether the encoder's cell state gets a gradient.
   *
   * @var double forget_bias.
   */
  double forget_bias;

  /**
   * Which model it is: 0 for the encoder, 1 for the decoder.
   *
   * @var int infinite_index.
   */
  int infinite_index;
};

/**
 * Check that a pair is refused when the gradient of one model alone isn't finite, and that neither
 * model changes.
 *
 * The input gates and the output gates are open, and all other weights are 0, so every state is 0.
 * The first class is sure and wrong: the loss is 100, and the gradient by the candidate's bias is
 * twice the output's weight.
 *
 * @param const struct infinite_gradient_case *test
 *   The case.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_gradient(const struct infinite_gradient_case *test) {
  const struct lstm_model_options encoder_options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5, .gradient_limit = 1.0};
  const struct lstm_model_options decoder_options = {.input_size = 2, .states_size = 1, .output_size = 2, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.5, .gradient_limit = 1.0};
  const double second_class[] = {0.0, 1.0};
  struct lstm_pair *pair = create_pair(&encoder_options, &decoder_options);
  struct matrix *input = matrix_from_array(&test->input, 1, 1);
  struct matrix *expected = matrix_from_array(second_class, 1, 2);
  if (pair == NULL || input == NULL || expected == NULL) {
    lstm_pair_destroy(pair);
    matrix_destroy(input);
    matrix_destroy(expected);
    return unit_test_report(test->name, 0, "the pair can be created");
  }
  struct lstm_cell *const cells[] = {pair->encoder->cell, pair->decoder->cell};
  for (int i = 0; i < 2; i++) {
    lstm_internal_parameters_clear(cells[i]->params);
    cells[i]->params->layers[LSTM_INPUT_GATE].bias->items[0] = 40.0;
    cells[i]->params->layers[LSTM_OUTPUT_GATE].bias->items[0] = 40.0;
  }
  const struct lstm_layer *layers = cells[1]->params->layers;
  layers[LSTM_FORGET_GATE].bias->items[0] = test->forget_bias;
  layers[LSTM_CELL_OUTPUT].weights->items[0] = test->output_weight;
  layers[LSTM_CELL_OUTPUT].weights->items[1] = -test->output_weight;
  layers[LSTM_CELL_OUTPUT].bias->items[0] = 100.0;

  // The same question twice.
  struct matrix *const inputs[] = {input, input};
  struct matrix *const answers[] = {expected, expected};
  double loss = UNTOUCHED_LOSS;
  int status = lstm_pair_train(pair, inputs, answers, 2, &loss);
  int failures = test_log_expect(test->name, status, "The gradient isn't finite");
  int is_other_finite = lstm_internal_parameters_are_finite(cells[1 - test->infinite_index]->gradients);
  int is_own_finite = lstm_internal_parameters_are_finite(cells[test->infinite_index]->gradients);
  failures += unit_test_report(test->name, is_other_finite != 0 && is_own_finite == 0, "the other model's gradient is finite");
  int is_same = cells[0]->params->layers[LSTM_CANDIDATE].weights->items[0] == 0.0 && layers[LSTM_CELL_OUTPUT].bias->items[0] == 100.0;
  failures += unit_test_report(test->name, is_same != 0 && loss == UNTOUCHED_LOSS, "the weights and the loss are as they were");
  lstm_pair_destroy(pair);
  matrix_destroy(input);
  matrix_destroy(expected);
  return failures;
}

/**
 * Check a gradient that is too large in either model.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_gradients(void) {
  static const struct infinite_gradient_case tests[] = {
    {"a gradient that is too large for the encoder", 1e300, 1e10, 40.0, 0},
    {"a gradient that is too large for the decoder", 0.5, 1.7e308, -800.0, 1},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failures += check_infinite_gradient(&tests[i]);
  }
  return failures;
}

/**
 * Check that the decoder reads the first of several classes that are equally likely. All weights
 * are 0 but those of its candidate, 1, 2 and -3 by class, and those of its output, 4, -2 and 1. So
 * the first step, which reads zeros, gives all classes alike, and the second one shows which class
 * it has read.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_equal_classes(void) {
  static const double candidate_weights[CLASS_COUNT] = {1.0, 2.0, -3.0};
  static const double output_weights[CLASS_COUNT] = {4.0, -2.0, 1.0};

  // From the program behind the tables: the softmax of 4h, -2h and h, with h = tanh(tanh(1) / 2) /
  // 2.
  static const double second_step[CLASS_COUNT] = {0.5219386396441698, 0.175449557375736, 0.3026118029800942};
  const struct lstm_model_options encoder = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER};
  const struct lstm_model_options decoder = {.input_size = CLASS_COUNT, .states_size = 1, .output_size = CLASS_COUNT, .output = LSTM_OUTPUT_CLASS};
  struct lstm_pair *pair = create_pair(&encoder, &decoder);
  struct matrix *input = matrix_create(1, 1);
  if (pair == NULL || input == NULL) {
    lstm_pair_destroy(pair);
    matrix_destroy(input);
    return unit_test_report("classes that are equally likely", 0, "the pair can be created");
  }
  const struct lstm_cell_trainable_params *params = pair->decoder->cell->params;
  lstm_internal_parameters_clear(pair->encoder->cell->params);
  lstm_internal_parameters_clear(params);
  for (int i = 0; i < CLASS_COUNT; i++) {
    params->layers[LSTM_CANDIDATE].weights->items[i] = candidate_weights[i];
    params->layers[LSTM_CELL_OUTPUT].weights->items[i] = output_weights[i];
  }
  struct matrix *answer = lstm_pair_predict(pair, input, 2);
  int failures = unit_test_report("classes that are equally likely", answer != NULL, "the pair answers");
  if (answer != NULL) {
    int is_equal = answer->items[0] == answer->items[1] && answer->items[1] == answer->items[2];
    failures += unit_test_report("classes that are equally likely", is_equal, "the first step gives them");
    failures += unit_test_array("the step behind classes that are equally likely", &answer->items[CLASS_COUNT], second_step, CLASS_COUNT, TOLERANCE);
  }
  matrix_destroy(answer);
  matrix_destroy(input);
  lstm_pair_destroy(pair);
  return failures;
}

/**
 * Check that one learning rate that isn't allowed changes neither model, and what happens without a
 * pair.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_rates(void) {
  struct lstm_model_options encoder = get_encoder_options();
  struct lstm_model_options decoder = get_decoder_options();
  encoder.learning_rate = 0.5;
  decoder.learning_rate = 0.25;
  struct lstm_pair *pair = create_pair(&encoder, &decoder);
  if (pair == NULL) {
    return unit_test_report("the refused learning rates of a pair", 0, "the pair can be created");
  }
  static const char *const names[] = {"a negative learning rate for the encoder", "a learning rate for the decoder that isn't a number"};
  static const double encoder_rates[] = {-0.5, 0.125};
  static const double decoder_rates[] = {0.125, NAN};
  int failures = 0;
  for (int i = 0; i < 2; i++) {
    int status = lstm_pair_set_learning_rates(pair, encoder_rates[i], decoder_rates[i]);
    failures += test_log_expect(names[i], status, "A cell's learning rate must be");
    int is_encoder_right = test_model_has_options(pair->encoder, &encoder);
    int is_decoder_right = test_model_has_options(pair->decoder, &decoder);
    failures += unit_test_report(names[i], is_encoder_right != 0 && is_decoder_right != 0, "both models keep theirs");
  }
  int zero_status = lstm_pair_set_learning_rates(pair, 0.0, 0.0);
  failures += unit_test_report("learning rates of 0", zero_status == 0, "they are allowed");
  lstm_pair_destroy(pair);

  // Without a pair.
  const struct lstm_model *none = lstm_pair_get_encoder(NULL);
  failures += test_log_expect("the encoder of no pair", none == NULL, "There is no pair that has an encoder");
  none = lstm_pair_get_decoder(NULL);
  failures += test_log_expect("the decoder of no pair", none == NULL, "There is no pair that has a decoder");
  int status = lstm_pair_set_learning_rates(NULL, 0.5, 0.5);
  failures += test_log_expect("the learning rates of no pair", status, "There is no pair whose learning rates could change");
  return failures;
}

/**
 * Check what a program can see and change in a pair: the options of the two models that it lends,
 * and their learning rates.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_learning_rates(void) {
  struct pair_scene scene;
  struct pair_scene other;
  int status = create_scene(&scene, 0.5, 0.25, 0.05);
  status += create_scene(&other, 0.125, 0.75, 0.05);
  if (status != 0) {
    free_scene(&scene);
    free_scene(&other);
    return 1;
  }
  struct lstm_model_options encoder = get_encoder_options();
  struct lstm_model_options decoder = get_decoder_options();
  encoder.gradient_limit = 0.05;
  decoder.gradient_limit = 0.05;
  encoder.learning_rate = 0.5;
  decoder.learning_rate = 0.25;
  const struct lstm_model *lent_encoder = lstm_pair_get_encoder(scene.pair);
  const struct lstm_model *lent_decoder = lstm_pair_get_decoder(scene.pair);
  int is_encoder_right = test_model_has_options(lent_encoder, &encoder);
  int is_decoder_right = test_model_has_options(lent_decoder, &decoder);
  int failures = unit_test_report("the models that a pair lends", is_encoder_right != 0 && is_decoder_right != 0, "each has its own options");

  // Two pairs that differ in nothing but the way to their learning rates.
  status = lstm_pair_set_learning_rates(scene.pair, 0.125, 0.75);
  encoder.learning_rate = 0.125;
  decoder.learning_rate = 0.75;
  is_encoder_right = test_model_has_options(lent_encoder, &encoder);
  is_decoder_right = test_model_has_options(lent_decoder, &decoder);
  failures += unit_test_report("the changed learning rates of a pair", status == 0 && is_encoder_right != 0 && is_decoder_right != 0, "each model has its own");
  status += lstm_pair_train(scene.pair, scene.inputs, scene.expected, QUESTION_COUNT, NULL);
  status += lstm_pair_train(other.pair, other.inputs, other.expected, QUESTION_COUNT, NULL);
  double weights[WEIGHT_COUNT];
  copy_weights(other.pair, 0, weights);
  int changed_count = count_changed_weights(scene.pair, weights);
  failures += unit_test_report("the changed learning rates of a pair", status == 0 && changed_count == 0, "the next update uses them");
  free_scene(&scene);
  free_scene(&other);
  return failures;
}

/**
 * Check that a training is refused with its reason, and changes neither a weight nor the loss.
 *
 * @param struct pair_scene *scene
 *   The scene. One of its matrices or weights is what is refused.
 * @param const char *name
 *   What is refused.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   The number of failed checks.
 */
static int expect_refused_training(struct pair_scene *scene, const char *name, const char *reason) {
  double before[WEIGHT_COUNT];
  copy_weights(scene->pair, 0, before);
  double loss = UNTOUCHED_LOSS;
  int status = lstm_pair_train(scene->pair, scene->inputs, scene->expected, QUESTION_COUNT, &loss);
  int failures = test_log_expect(name, status == 1, reason);
  int changed_count = count_changed_weights(scene->pair, before);
  failures += unit_test_report(name, changed_count == 0 && loss == UNTOUCHED_LOSS, "the weights and the loss are as they were");
  return failures;
}

/**
 * Check a matrix in place of the second question or answer.
 *
 * @param struct pair_scene *scene
 *   The scene.
 * @param struct matrix **place
 *   Where the matrix goes.
 * @param struct matrix *matrix
 *   The matrix, or NULL.
 * @param const char *name
 *   What is refused.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   The number of failed checks.
 */
static int expect_refused_matrix(struct pair_scene *scene, struct matrix **place, struct matrix *matrix, const char *name, const char *reason) {
  struct matrix *accepted = *place;
  *place = matrix;
  int failures = expect_refused_training(scene, name, reason);
  *place = accepted;
  return failures;
}

/**
 * Check what a training and an answer refuse in their arguments.
 *
 * @param struct pair_scene *scene
 *   The scene.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_arguments(struct pair_scene *scene) {
  const char *const sequence_reason = "A training needs at least one sequence";
  struct matrix *const *inputs = scene->inputs;
  struct matrix *const *expected = scene->expected;
  int status = lstm_pair_train(NULL, inputs, expected, QUESTION_COUNT, NULL);
  int failures = test_log_expect("a training without a pair", status == 1, "There is no pair to train");
  status = lstm_pair_train(scene->pair, NULL, expected, QUESTION_COUNT, NULL);
  failures += test_log_expect("a pair's training without questions", status == 1, sequence_reason);
  status = lstm_pair_train(scene->pair, inputs, NULL, QUESTION_COUNT, NULL);
  failures += test_log_expect("a pair's training without answers", status == 1, sequence_reason);
  status = lstm_pair_train(scene->pair, inputs, expected, 0, NULL);
  failures += test_log_expect("a pair's training with nothing", status == 1, sequence_reason);

  // Matrices of a wrong shape, and with wrong numbers.
  double zeros[8] = {0.0};
  double endless[2] = {0.0, (double)INFINITY};
  struct matrix no_rows = {.items = zeros, .rows = 0, .columns = CLASS_COUNT};
  struct matrix four_columns = {.items = zeros, .rows = 1, .columns = 4};
  struct matrix no_class = {.items = zeros, .rows = 1, .columns = CLASS_COUNT};
  struct matrix no_number = {.items = endless, .rows = 1, .columns = INPUT_SIZE};
  struct matrix question_without_array = {.items = NULL, .rows = 1, .columns = INPUT_SIZE};
  struct matrix answer_without_array = {.items = NULL, .rows = 1, .columns = CLASS_COUNT};
  struct matrix **input = &scene->inputs[1];
  struct matrix **answer = &scene->expected[1];
  failures += expect_refused_matrix(scene, input, NULL, "a missing question", "A sequence needs a matrix with input_size columns");
  failures += expect_refused_matrix(scene, input, &four_columns, "a question with too many columns", "A sequence needs a matrix with input_size columns");
  failures += expect_refused_matrix(scene, input, &question_without_array, "a question without its array", "A sequence needs a matrix with input_size columns");
  failures += expect_refused_matrix(scene, input, &no_number, "an infinite question", "An input of a sequence isn't a finite number");
  failures += expect_refused_matrix(scene, answer, NULL, "a missing answer", "A sequence needs a matrix of expected outputs");
  failures += expect_refused_matrix(scene, answer, &four_columns, "an answer with too many columns", "A sequence needs a matrix of expected outputs");
  failures += expect_refused_matrix(scene, answer, &no_rows, "an answer without a step", "A sequence needs from one expected output");
  failures += expect_refused_matrix(scene, answer, &answer_without_array, "an answer without its array", "An expected output of a sequence has no array");
  failures += expect_refused_matrix(scene, answer, &no_class, "an answer without a class", "An expected output of a sequence isn't finite");

  // The questions alone.
  const struct matrix *prediction = lstm_pair_predict(NULL, inputs[0], 1);
  failures += test_log_expect("an answer without a pair", prediction == NULL, "A prediction needs a pair");
  prediction = lstm_pair_predict(scene->pair, inputs[0], 0);
  failures += test_log_expect("an answer of no step", prediction == NULL, "A prediction needs a pair");
  prediction = lstm_pair_predict(scene->pair, NULL, 1);
  failures += test_log_expect("an answer without a question", prediction == NULL, "A sequence needs a matrix with input_size columns");
  prediction = lstm_pair_predict(scene->pair, &question_without_array, 1);
  failures += test_log_expect("an answer to a question without its array", prediction == NULL, "A sequence needs a matrix with input_size columns");
  return failures;
}

/**
 * Check that a pair survives a calculation that gives no finite number, in either model.
 *
 * @param struct pair_scene *scene
 *   The scene. Its weights are changed here.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_results(struct pair_scene *scene) {
  const char *const output_reason = "The output of a step isn't a finite number";
  struct lstm_cell *const cells[] = {scene->pair->encoder->cell, scene->pair->decoder->cell};
  static const char *const names[] = {"an infinite output of the encoder", "an infinite output of the decoder"};
  static const char *const prediction_names[] = {"a prediction with an infinite output of the encoder", "a prediction with an infinite output of the decoder"};
  int failures = 0;
  for (int i = 0; i < 2; i++) {
    double *bias = cells[i]->params->layers[LSTM_CELL_OUTPUT].bias->items;
    double kept = bias[0];
    bias[0] = (double)INFINITY;
    failures += expect_refused_training(scene, names[i], output_reason);
    const struct matrix *prediction = lstm_pair_predict(scene->pair, scene->inputs[0], 2);
    failures += test_log_expect(prediction_names[i], prediction == NULL, output_reason);
    bias[0] = kept;
  }

  // The right class is impossible: its loss is too large for a double.
  struct lstm_layer decoder_output = cells[1]->params->layers[LSTM_CELL_OUTPUT];
  double *decoder_bias = decoder_output.bias->items;
  double kept = decoder_bias[0];
  decoder_bias[0] = DBL_MAX;
  decoder_bias[1] = -DBL_MAX;
  failures += expect_refused_training(scene, "an infinite loss of a pair", "The loss of a training isn't a finite number");
  decoder_bias[0] = kept;
  decoder_bias[1] = kept;

  // A learning rate that makes the weights of one model infinite. The other one doesn't change
  // either. Steep output weights make both gradients larger than 1.
  struct matrix *output_weights = decoder_output.weights;
  for (int i = 0; i < output_weights->rows * output_weights->columns; i++) {
    output_weights->items[i] *= 1000.0;
  }
  static const char *const cases[] = {"an infinite weight of the encoder", "an infinite weight of the decoder"};
  for (int i = 0; i < 2; i++) {
    double kept_rate = cells[i]->learning_rate;
    cells[i]->learning_rate = DBL_MAX;
    failures += expect_refused_training(scene, cases[i], "An update would make a weight that isn't a finite number");
    cells[i]->learning_rate = kept_rate;
  }
  return failures;
}

/**
 * Check what is refused, with a scene for each group.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refusals(void) {
  int failures = check_unfit_options();
  failures += check_refused_models();
  failures += check_refused_limits();
  failures += check_infinite_gradients();
  failures += check_equal_classes();
  failures += check_learning_rates();
  failures += check_refused_rates();
  struct pair_scene scene;
  int status = create_scene(&scene, 0.5, 0.5, 0.0);
  failures += (status == 0) ? check_refused_arguments(&scene) : 1;
  free_scene(&scene);
  status = create_scene(&scene, 0.5, 0.5, 0.0);
  failures += (status == 0) ? check_infinite_results(&scene) : 1;
  free_scene(&scene);
  return failures;
}

/**
 * Create a pair, ask it, train it, and free it.
 *
 * @param void *context
 *   The questions and answers, a struct pair_scene.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result train_new_pair(void *context) {
  const struct pair_scene *scene = context;
  const struct lstm_model_options encoder = get_encoder_options();
  const struct lstm_model_options decoder = get_decoder_options();
  struct lstm_pair *pair = create_pair(&encoder, &decoder);
  if (pair == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct matrix *answer = lstm_pair_predict(pair, scene->inputs[0], 2);
  int status = lstm_pair_train(pair, scene->inputs, scene->expected, QUESTION_COUNT, NULL);
  int is_missing = answer == NULL || status != 0;
  matrix_destroy(answer);
  lstm_pair_destroy(pair);
  return (is_missing != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Create a pair, ask it, train it, and stop at the first failure.
 *
 * @param void *context
 *   The questions and answers, a struct pair_scene.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result use_pair(void *context) {
  const struct pair_scene *scene = context;
  const struct lstm_model_options encoder = get_encoder_options();
  const struct lstm_model_options decoder = get_decoder_options();
  struct lstm_pair *pair = create_pair(&encoder, &decoder);
  if (pair == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct matrix *answer = lstm_pair_predict(pair, scene->inputs[0], 2);
  int status = (answer == NULL) ? 1 : lstm_pair_train(pair, scene->inputs, scene->expected, QUESTION_COUNT, NULL);
  matrix_destroy(answer);
  lstm_pair_destroy(pair);
  return (status != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Check a pair with too little memory, and that it asks for none after the longest sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_memory(void) {
  struct pair_scene scene;
  if (create_scene(&scene, 0.5, 0.5, 1.0) != 0) {
    free_scene(&scene);
    return 1;
  }
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = train_new_pair, .context = &scene, .request_count = 0, .most_rounds = MOST_ROUNDS};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  int failures = unit_test_report("creating, asking and training a pair", is_right, text);

  failures += test_log_expect_each_time("a pair says that the memory is missing", use_pair, &scene);

  // Each request of the first training fails in turn, until none does. The weights wait for it.
  double before[WEIGHT_COUNT];
  copy_weights(scene.pair, 0, before);
  int status = 1;
  int changed_count = 0;
  size_t failed_count = 0;
  while (status != 0 && failed_count < MOST_ROUNDS) {
    allocator_counter_fail_once(counter, failed_count + 1);
    status = lstm_pair_train(scene.pair, scene.inputs, scene.expected, QUESTION_COUNT, NULL);
    allocator_counter_fail_none(counter);
    changed_count += (count_changed_weights(scene.pair, before) == 0) ? 0 : 1;
    failed_count += (status != 0) ? 1 : 0;
  }
  failures += unit_test_report("a pair's training without enough memory", status == 0 && failed_count > 0 && changed_count == 1, "only the one that works changes the weights");
  size_t calls_before = allocator_counter_calls(counter);
  for (int update = 0; update < 100 && status == 0; update++) {
    status = lstm_pair_train(scene.pair, scene.inputs, scene.expected, QUESTION_COUNT, NULL);
  }
  size_t call_count = allocator_counter_calls(counter) - calls_before;
  failures += unit_test_report("100 more trainings of a pair", status == 0 && call_count == 0, "they ask for no memory");
  free_scene(&scene);
  return failures;
}

/** {@inheritdoc} */
int run_lstm_pair_unit_tests(void) {
  int failures = check_first_weights();
  failures += check_known_values();
  failures += check_gradient();
  failures += check_update(0.0, 0, "a pair's update without a limit");
  failures += check_update(100.0, 0, "a pair's update within the limit");
  failures += check_update(0.05, 1, "a pair's update over the limit");
  failures += check_memory();
  if (test_log_start() != 0) {
    return EXIT_FAILURE;
  }
  failures += check_refusals();
  test_log_stop();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
