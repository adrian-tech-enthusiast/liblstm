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
 * @file pair_unit_tests.c
 * @brief The tests of an encoder with its decoder: the numbers of a second program, the updates,
 *   and what a pair refuses.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <num.h>
#include <test.h>
#include <test_numbers.h>
#include "pair_unit_tests.h"
#include "samples.h"

/**
 * The sizes of the pair, and how many questions it learns from.
 */
#define INPUT_SIZE 2
#define STATES_SIZE 2
#define CLASS_COUNT 3
#define QUESTION_COUNT 2

/**
 * How many weights and biases it has. The encoder has the first ones.
 */
#define WEIGHT_COUNT 97
#define ENCODER_WEIGHT_COUNT 40

/**
 * How many steps the longer question has, and the longer answer.
 */
#define MOST_READ 3
#define MOST_WRITTEN 4

/**
 * How far a result may be from the one of the second program.
 */
#define TOLERANCE 1e-14

/**
 * The weights and biases, in the order of the list: the encoder, the decoder and its output.
 *
 * The loss and the answer below come from the second program that gradient_unit_tests.c describes:
 * it runs the encoder over a question, and the decoder from the encoder's last states over the
 * answer. The decoder reads zeros first, and then the right class of the step before for the loss,
 * or its own likeliest class for the answer.
 */
static const double known_weights[WEIGHT_COUNT] = {
  -0.53, -0.84, -0.45, -0.24, 0.43, -0.88, -0.75, -0.68,
  0.75, -0.29,
  -0.85, 0.38, -0.35, 0.51, -0.28, 0.13, 0.49, -0.43,
  -0.09, 0.65,
  0.77, -0.14, -0.63, 0.22, 0.26, 0.56, -0.81, 0.68,
  0.09, 0.19,
  -0.87, 0.23, -0.57, 0.67, -0.89, 0.08, -0.79, 0.83,
  0.31, 0.03,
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
 * A pair with the known weights, and the questions with their answers.
 */
struct scene {

  /**
   * The pair.
   *
   * @var struct lstm_pair *pair.
   */
  struct lstm_pair *pair;

  /**
   * The numbers of the longer question. The other one has only its first step.
   *
   * @var double question[MOST_READ * INPUT_SIZE].
   */
  double question[MOST_READ * INPUT_SIZE];

  /**
   * The right answers: the classes 1 and 0, and the classes 2, 2, 1 and 0.
   *
   * @var double answer[6 * CLASS_COUNT].
   */
  double answer[6 * CLASS_COUNT];

  /**
   * The questions, as the pair reads them.
   *
   * @var struct matrix inputs[QUESTION_COUNT].
   */
  struct matrix inputs[QUESTION_COUNT];

  /**
   * The answers, as the pair reads them.
   *
   * @var struct matrix answers[QUESTION_COUNT].
   */
  struct matrix answers[QUESTION_COUNT];

  /**
   * Both, as a training takes them.
   *
   * @var struct lstm_example examples[QUESTION_COUNT].
   */
  struct lstm_example examples[QUESTION_COUNT];
};

/**
 * Give the options of the pair.
 *
 * @param double encoder_rate
 *   The learning rate of the encoder.
 * @param double decoder_rate
 *   The learning rate of the decoder.
 * @param double gradient_limit
 *   The limit of the gradient.
 *
 * @return struct lstm_pair_options
 *   The options.
 */
static struct lstm_pair_options get_options(double encoder_rate, double decoder_rate, double gradient_limit) {
  const struct lstm_pair_options options = {
    .input_size = INPUT_SIZE,
    .states_size = STATES_SIZE,
    .class_count = CLASS_COUNT,
    .learning_rates = {.encoder = encoder_rate, .decoder = decoder_rate},
    .gradient_limit = gradient_limit,
  };
  return options;
}

/**
 * Create the pair with its known weights, and its two questions.
 *
 * @param struct scene *scene
 *   The scene. It has to stay where it is, because its parts point into it.
 * @param const struct lstm_pair_options *options
 *   The options of the pair. lstm_pair_destroy() frees it.
 */
static void create_scene(struct scene *scene, const struct lstm_pair_options *options) {
  static const size_t classes[] = {1, 0, 2, 2, 1, 0};
  *scene = (struct scene){.pair = sample_create_pair(options, 12), .question = {0.5, -1.0, 1.5, 0.25, -0.75, 2.0}};
  for (size_t step = 0; step < 6; step++) {
    scene->answer[(step * CLASS_COUNT) + classes[step]] = 1.0;
  }
  scene->inputs[0] = (struct matrix){.items = scene->question, .row_count = MOST_READ, .column_count = INPUT_SIZE};
  scene->inputs[1] = (struct matrix){.items = scene->question, .row_count = 1, .column_count = INPUT_SIZE};
  scene->answers[0] = (struct matrix){.items = scene->answer, .row_count = 2, .column_count = CLASS_COUNT};
  scene->answers[1] = (struct matrix){.items = &scene->answer[2 * CLASS_COUNT], .row_count = MOST_WRITTEN, .column_count = CLASS_COUNT};
  for (size_t i = 0; i < QUESTION_COUNT; i++) {
    scene->examples[i] = (struct lstm_example){.input = &scene->inputs[i], .expected = &scene->answers[i]};
  }
  sample_set_pair(scene->pair, known_weights);
}

/**
 * Tell whether a pair has some options.
 *
 * @param const struct lstm_pair *pair
 *   The pair.
 * @param const struct lstm_pair_options *expected
 *   The options.
 *
 * @return bool
 *   True when every one is the same.
 */
static bool has_options(const struct lstm_pair *pair, const struct lstm_pair_options *expected) {
  const struct lstm_pair_options options = lstm_pair_options(pair);
  const struct lstm_pair_rates *rates = &options.learning_rates;
  bool has_sizes = (options.input_size == expected->input_size && options.states_size == expected->states_size && options.class_count == expected->class_count);
  bool has_rates = (rates->encoder == expected->learning_rates.encoder && rates->decoder == expected->learning_rates.decoder);
  return has_sizes && has_rates && options.gradient_limit == expected->gradient_limit;
}

/**
 * Compare the loss and the answer of the pair with the numbers of the second program.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_known_values(void) {
  const struct lstm_pair_options options = get_options(0.5, 0.5, PARAMETER_NO_LIMIT);
  struct scene scene;
  create_scene(&scene, &options);
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  struct sample_numbers gradients[2];
  size_t failures = 0;

  // The second round comes after a longer question and a shorter answer.
  for (size_t round = 0; round < 2; round++) {
    struct matrix *answer = NULL;
    enum lstm_status status = lstm_pair_predict(scene.pair, MOST_WRITTEN, &scene.inputs[0], &answer);
    unit_test_begin_numbered_case("the known pair, round", round);
    failures += sample_check_status("the status of an answer", status, LSTM_OK);
    failures += unit_test_report("the answer", "it is there", answer != NULL);
    if (answer != NULL) {
      failures += unit_test_report("the answer", "it has a row for each step", answer->row_count == MOST_WRITTEN && answer->column_count == CLASS_COUNT);
      failures += unit_test_close_array("the answer", tolerance, answer->items, greedy_answer, MOST_WRITTEN * CLASS_COUNT);
    }
    matrix_destroy(&answer);
    struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
    status = lstm_pair_measure(scene.pair, scene.examples, QUESTION_COUNT, &measure);
    failures += sample_check_status("the status of a measure", status, LSTM_OK);
    failures += unit_test_close_value("the loss", tolerance, measure.loss, known_loss);
    double loss = SAMPLE_UNTOUCHED;
    status = lstm_pair_compute_gradient(scene.pair, &scene.examples[round], &loss);
    gradients[round] = sample_pair_gradient(scene.pair);
    failures += sample_check_status("the status of a gradient", status, LSTM_OK);
    unit_test_end_case();
  }

  // The same gradient again, after that of the other question.
  double loss = SAMPLE_UNTOUCHED;
  enum lstm_status status = lstm_pair_compute_gradient(scene.pair, &scene.examples[0], &loss);
  const struct sample_numbers again = sample_pair_gradient(scene.pair);
  failures += sample_check_status("the gradient of a question again: the status", status, LSTM_OK);
  failures += unit_test_identical("the gradient of a question again", again.items, gradients[0].items, again.count);
  bool is_same = sample_are_same(&gradients[0], &gradients[1]);
  failures += unit_test_bool("the gradients of two questions are the same", is_same, false);

  // One step is the beginning of the same answer.
  struct matrix *answer = NULL;
  status = lstm_pair_predict(scene.pair, 1, &scene.inputs[0], &answer);
  failures += sample_check_status("an answer of one step: the status", status, LSTM_OK);
  failures += unit_test_report("an answer of one step", "it is there", answer != NULL);
  if (answer != NULL) {
    failures += unit_test_size("an answer of one step: its rows", answer->row_count, 1);
    failures += unit_test_close_array("an answer of one step", tolerance, answer->items, greedy_answer, CLASS_COUNT);
  }
  matrix_destroy(&answer);
  const struct sample_numbers after = sample_pair_weights(scene.pair);
  failures += unit_test_size("the known pair: its weights", after.count, WEIGHT_COUNT);
  failures += unit_test_identical("the weights after answers, measures and gradients", after.items, known_weights, WEIGHT_COUNT);
  lstm_pair_destroy(&scene.pair);
  return failures;
}

/**
 * Check what the share of right answers of a pair counts: each step once, with the right class of
 * the step before as what the decoder reads. The weights make the pair say again what it reads.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_right_share(void) {
  const struct lstm_pair_options options = get_options(0.0, 0.0, 0.0);
  struct scene scene;
  create_scene(&scene, &options);
  sample_set_pair(scene.pair, NULL);
  const struct parameter_block candidate = sample_pair_block(scene.pair, "decoder, candidate, weight");
  const struct parameter_block forget_bias = sample_pair_block(scene.pair, "decoder, forget gate, bias");
  const struct parameter_block output = sample_pair_block(scene.pair, "output, weight");

  // Of the two states, only the first one is above 0 after the class 0, only the second one after
  // the class 1, and both are below 0 after the class 2. The output makes the same class of them.
  static const double candidate_weights[] = {50.0, 0.0, -50.0, 0.0, 0.0, 0.0, 50.0, -50.0, 0.0, 0.0};
  static const double output_weights[] = {20.0, 0.0, 0.0, 20.0, -20.0, -20.0};
  num_copy(candidate_weights, candidate.values, candidate.count);
  num_copy(output_weights, output.values, output.count);
  num_fill(-800.0, forget_bias.values, forget_bias.count);

  // The right answers are 1, 0 and 2, 2, 1, 0. At the first step all classes are equally likely,
  // and the first one counts. So the pair says 0, 1 and 0, 2, 2, 1, and has only the second 2
  // right.
  struct lstm_measure measure = {.right_share = SAMPLE_UNTOUCHED};
  enum lstm_status status = lstm_pair_measure(scene.pair, scene.examples, QUESTION_COUNT, &measure);
  size_t failures = sample_check_status("a pair that says what it reads: the status", status, LSTM_OK);
  failures += unit_test_value("a pair that says what it reads: the share of right answers", measure.right_share, 1.0 / 6.0);

  // The other way round, the question without a right answer comes last.
  const struct lstm_example turned_examples[] = {scene.examples[1], scene.examples[0]};
  measure.right_share = SAMPLE_UNTOUCHED;
  status = lstm_pair_measure(scene.pair, turned_examples, QUESTION_COUNT, &measure);
  failures += sample_check_status("the questions the other way round: the status", status, LSTM_OK);
  failures += unit_test_value("the questions the other way round: the share of right answers", measure.right_share, 1.0 / 6.0);
  lstm_pair_destroy(&scene.pair);
  return failures;
}

/**
 * One kind of update.
 */
struct update_case {

  /**
   * What the case shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The learning rates of the encoder and of the decoder.
   *
   * @var double rates[2].
   */
  double rates[2];

  /**
   * The limit of the gradient.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * True when the gradient is above it.
   *
   * @var bool is_limited.
   */
  bool is_limited;
};

/**
 * Check that an update is a step of gradient descent: each half with its own learning rate, and one
 * limit over both.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_updates(void) {
  static const struct update_case cases[] = {
    {"a pair without a limit", {0.5, 0.25}, PARAMETER_NO_LIMIT, false},
    {"a pair within the limit", {0.5, 0.25}, 100.0, false},
    {"a pair over the limit", {0.5, 0.25}, 0.05, true},
    {"an encoder that doesn't learn", {0.0, 0.25}, PARAMETER_NO_LIMIT, false},
    {"a decoder that doesn't learn", {0.5, 0.0}, PARAMETER_NO_LIMIT, false},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    const struct lstm_pair_options options = get_options(cases[i].rates[0], cases[i].rates[1], cases[i].gradient_limit);
    struct scene scene;
    create_scene(&scene, &options);

    // The mean of the two gradients, each on its own.
    double mean[WEIGHT_COUNT] = {0.0};
    size_t right_count = 0;
    for (size_t j = 0; j < QUESTION_COUNT; j++) {
      enum lstm_status status = lstm_pair_compute_gradient(scene.pair, &scene.examples[j], NULL);
      const struct sample_numbers gradient = sample_pair_gradient(scene.pair);
      right_count += (status == LSTM_OK) ? 1 : 0;
      num_add_multiple(1.0 / QUESTION_COUNT, gradient.items, mean, WEIGHT_COUNT);
    }
    double square_sum = num_dot_product(mean, mean, WEIGHT_COUNT);
    double length = sqrt(square_sum);
    double factor = (length > cases[i].gradient_limit) ? cases[i].gradient_limit / length : 1.0;
    double expected[WEIGHT_COUNT];
    num_copy(known_weights, expected, WEIGHT_COUNT);
    num_add_multiple(-cases[i].rates[0] * factor, mean, expected, ENCODER_WEIGHT_COUNT);
    num_add_multiple(-cases[i].rates[1] * factor, &mean[ENCODER_WEIGHT_COUNT], &expected[ENCODER_WEIGHT_COUNT], WEIGHT_COUNT - ENCODER_WEIGHT_COUNT);
    double loss = SAMPLE_UNTOUCHED;
    enum lstm_status status = lstm_pair_train(scene.pair, scene.examples, QUESTION_COUNT, &loss);
    const struct sample_numbers weights = sample_pair_weights(scene.pair);
    struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
    unit_test_begin_case(cases[i].name);
    failures += unit_test_size("the questions that have a gradient", right_count, QUESTION_COUNT);
    failures += unit_test_bool("the gradient is above its limit", length > cases[i].gradient_limit, cases[i].is_limited);
    failures += sample_check_status("the status of the training", status, LSTM_OK);
    failures += unit_test_close_value("the loss", tolerance, loss, known_loss);
    failures += unit_test_close_array("the new weights", tolerance, weights.items, expected, WEIGHT_COUNT);
    unit_test_end_case();
    lstm_pair_destroy(&scene.pair);
  }
  return failures;
}

/**
 * A pair in which the gradient of one half is too large for a double, and that of the other isn't.
 */
struct infinite_gradient_case {

  /**
   * What the case shows.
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
   * The weight from the state to the first class. That to the second class is its opposite.
   *
   * @var double output_weight.
   */
  double output_weight;

  /**
   * The bias of the decoder's forget gate: -800 shuts it, and 40 opens it.
   *
   * @var double forget_bias.
   */
  double forget_bias;

  /**
   * The first number of the half whose gradient isn't finite, and the one behind its last.
   *
   * @var size_t places[2].
   */
  size_t places[2];
};

/**
 * Check a gradient that is too large in one half: neither half may change. The mean of two
 * questions makes the share of each 1/2, and the gradient of the decoder too large only in their
 * sum.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_gradients(void) {
  // The encoder has 12 numbers, and the decoder 16 and then 4 for its output.
  static const struct infinite_gradient_case cases[] = {
    {"a gradient that is too large for the encoder", 1e300, 1e10, 40.0, {0, 12}},
    {"a gradient that is too large for the decoder", 0.5, 1.7e308, -800.0, {12, 32}},
  };
  const struct lstm_pair_options options = {.input_size = 1, .states_size = 1, .class_count = 2, .learning_rates = {.encoder = 0.5, .decoder = 0.5}, .gradient_limit = 1.0};
  double second_class[] = {0.0, 1.0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct lstm_pair *pair = sample_create_pair(&options, 12);
    sample_set_pair(pair, NULL);
    static const char *const open_gates[] = {"encoder, input gate, bias", "encoder, output gate, bias", "decoder, input gate, bias", "decoder, output gate, bias"};
    for (size_t j = 0; j < sizeof(open_gates) / sizeof(open_gates[0]); j++) {
      const struct parameter_block bias = sample_pair_block(pair, open_gates[j]);
      bias.values[0] = 40.0;
    }
    const struct parameter_block forget_bias = sample_pair_block(pair, "decoder, forget gate, bias");
    const struct parameter_block output_weight = sample_pair_block(pair, "output, weight");
    const struct parameter_block output_bias = sample_pair_block(pair, "output, bias");
    forget_bias.values[0] = cases[i].forget_bias;
    output_weight.values[0] = cases[i].output_weight;
    output_weight.values[1] = -cases[i].output_weight;
    output_bias.values[0] = 100.0;
    const struct sample_numbers before = sample_pair_weights(pair);
    double number = cases[i].input;
    const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
    const struct matrix expected = {.items = second_class, .row_count = 1, .column_count = 2};
    const struct lstm_example examples[] = {{.input = &input, .expected = &expected}, {.input = &input, .expected = &expected}};
    double loss = SAMPLE_UNTOUCHED;
    enum lstm_status status = lstm_pair_train(pair, examples, 2, &loss);
    const struct sample_numbers after = sample_pair_weights(pair);
    const struct sample_numbers gradient = sample_pair_gradient(pair);
    size_t first = cases[i].places[0];
    size_t end = cases[i].places[1];
    bool is_own_finite = num_are_finite(&gradient.items[first], end - first);
    bool are_others_finite = num_are_finite(gradient.items, first) && num_are_finite(&gradient.items[end], gradient.count - end);
    unit_test_begin_case(cases[i].name);
    failures += sample_check_status("the status of the training", status, LSTM_RESULT_NOT_FINITE);
    failures += unit_test_size("the number of weights", gradient.count, 32);
    failures += unit_test_report("the gradient", "only that of this half isn't finite", are_others_finite && !is_own_finite);
    failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
    failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
    unit_test_end_case();
    lstm_pair_destroy(&pair);
  }
  return failures;
}

/**
 * Check what the decoder reads after a step whose classes are all equally likely: the first one.
 *
 * All weights are 0, but for the decoder's candidate and its output. So the decoder starts from
 * zeros, and its first step leaves them: the three classes are equally likely. What the second step
 * gives depends on the class that it reads.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_equal_classes(void) {
  static const double candidate_weights[CLASS_COUNT] = {1.0, 2.0, -3.0};
  static const double output_weights[CLASS_COUNT] = {4.0, -2.0, 1.0};

  // From the second program: the softmax of 4h, -2h and h, with h = tanh(tanh(1) / 2) / 2.
  static const double second_step[CLASS_COUNT] = {0.5219386396441698, 0.175449557375736, 0.3026118029800942};
  const struct lstm_pair_options options = {.input_size = 1, .states_size = 1, .class_count = CLASS_COUNT};
  struct lstm_pair *pair = sample_create_pair(&options, 12);
  sample_set_pair(pair, NULL);
  const struct parameter_block candidate = sample_pair_block(pair, "decoder, candidate, weight");
  const struct parameter_block output = sample_pair_block(pair, "output, weight");
  num_copy(candidate_weights, candidate.values, CLASS_COUNT);
  num_copy(output_weights, output.values, CLASS_COUNT);
  double number = 0.0;
  const struct matrix question = {.items = &number, .row_count = 1, .column_count = 1};
  struct matrix *answer = NULL;
  enum lstm_status status = lstm_pair_predict(pair, 2, &question, &answer);
  size_t failures = sample_check_status("classes that are equally likely: the status", status, LSTM_OK);
  failures += unit_test_report("classes that are equally likely", "there is an answer", answer != NULL);
  if (answer != NULL) {
    const double *first_step = answer->items;
    struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
    failures += unit_test_report("classes that are equally likely", "the first step gives them", first_step[0] == first_step[1] && first_step[1] == first_step[2]);
    failures += unit_test_close_array("the step behind classes that are equally likely", tolerance, &answer->items[CLASS_COUNT], second_step, CLASS_COUNT);
  }
  matrix_destroy(&answer);
  lstm_pair_destroy(&pair);
  return failures;
}

/**
 * Check the options of a pair, and that changed learning rates are those of the next update.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_learning_rates(void) {
  struct lstm_pair_options options = get_options(0.5, 0.25, 0.05);
  struct scene scene;
  create_scene(&scene, &options);
  bool has_same_options = has_options(scene.pair, &options);
  size_t failures = unit_test_report("the options of a new pair", "they are those of its creation", has_same_options);

  // Two pairs that differ in nothing but the way to their learning rates.
  options.learning_rates = (struct lstm_pair_rates){.encoder = 0.125, .decoder = 0.75};
  struct scene other;
  create_scene(&other, &options);
  enum lstm_status status = lstm_pair_set_learning_rates(scene.pair, &options.learning_rates);
  has_same_options = has_options(scene.pair, &options);
  failures += unit_test_report("changed learning rates", "the other options stay", status == LSTM_OK && has_same_options);
  status = lstm_pair_train(scene.pair, scene.examples, QUESTION_COUNT, NULL);
  enum lstm_status other_status = lstm_pair_train(other.pair, other.examples, QUESTION_COUNT, NULL);
  const struct sample_numbers weights = sample_pair_weights(scene.pair);
  const struct sample_numbers other_weights = sample_pair_weights(other.pair);
  failures += unit_test_report("changed learning rates", "both pairs learn", status == LSTM_OK && other_status == LSTM_OK);
  failures += unit_test_identical("changed learning rates: the next update uses them", weights.items, other_weights.items, weights.count);
  double largest_change = num_largest_distance(weights.items, known_weights, WEIGHT_COUNT);
  failures += unit_test_report("changed learning rates", "the weights change", largest_change > 0.0);

  static const char *const names[] = {"a negative learning rate for the encoder", "a learning rate for the decoder that isn't a number", "an infinite learning rate for the encoder", "two learning rates of 0"};
  static const struct lstm_pair_rates wrong_rates[] = {{.encoder = -0.5, .decoder = 0.5}, {.encoder = 0.5, .decoder = NAN}, {.encoder = INFINITY, .decoder = 0.5}, {.encoder = 0.0, .decoder = 0.0}};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    status = lstm_pair_set_learning_rates(scene.pair, &wrong_rates[i]);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_BAD_ARGUMENT);
    has_same_options = has_options(scene.pair, &options);
    failures += unit_test_report("the pair", "both halves keep theirs", has_same_options);
    unit_test_end_case();
  }
  status = lstm_pair_set_learning_rates(scene.pair, NULL);
  failures += sample_check_status("no learning rates: the status", status, LSTM_BAD_ARGUMENT);
  status = lstm_pair_set_learning_rates(NULL, &options.learning_rates);
  failures += sample_check_status("learning rates without a pair: the status", status, LSTM_BAD_ARGUMENT);
  options.learning_rates = (struct lstm_pair_rates){.encoder = 0.0, .decoder = 0.75};
  status = lstm_pair_set_learning_rates(scene.pair, &options.learning_rates);
  has_same_options = has_options(scene.pair, &options);
  failures += unit_test_report("a learning rate of 0 for the encoder", "it is allowed", status == LSTM_OK && has_same_options);
  options.learning_rates = (struct lstm_pair_rates){.encoder = 0.5, .decoder = 0.0};
  status = lstm_pair_set_learning_rates(scene.pair, &options.learning_rates);
  has_same_options = has_options(scene.pair, &options);
  failures += unit_test_report("a learning rate of 0 for the decoder", "it is allowed", status == LSTM_OK && has_same_options);
  const struct lstm_pair_options no_options = {.input_size = 0};
  has_same_options = has_options(NULL, &no_options);
  failures += unit_test_report("the options of no pair", "all of them are 0", has_same_options);
  lstm_pair_destroy(&scene.pair);
  lstm_pair_destroy(&other.pair);
  return failures;
}

/**
 * Check pairs whose own training is switched off, with two learning rates of 0 or a limit of 0:
 * another optimizer trains them.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_switched_off(void) {
  static const char *const names[] = {"a pair with two learning rates of 0", "a pair with a gradient limit of 0"};
  static const double rates[] = {0.0, 0.5};
  static const double limits[] = {1.0, 0.0};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    const struct lstm_pair_options options = get_options(rates[i], rates[i], limits[i]);
    struct scene scene;
    create_scene(&scene, &options);
    double loss = SAMPLE_UNTOUCHED;
    double gradient_loss = SAMPLE_UNTOUCHED;
    struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
    enum lstm_status train_status = lstm_pair_train(scene.pair, scene.examples, QUESTION_COUNT, &loss);
    const struct sample_numbers after = sample_pair_weights(scene.pair);
    enum lstm_status gradient_status = lstm_pair_compute_gradient(scene.pair, &scene.examples[1], &gradient_loss);
    enum lstm_status measure_status = lstm_pair_measure(scene.pair, &scene.examples[1], 1, &measure);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status of a training", train_status, LSTM_BAD_ARGUMENT);
    failures += unit_test_identical("the weights are as they were", after.items, known_weights, WEIGHT_COUNT);
    failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
    failures += sample_check_status("the status of a gradient", gradient_status, LSTM_OK);
    failures += sample_check_status("the status of a measure", measure_status, LSTM_OK);
    failures += unit_test_value("both have the same loss", gradient_loss, measure.loss);
    unit_test_end_case();
    lstm_pair_destroy(&scene.pair);
  }
  return failures;
}

/**
 * Options that a new pair refuses.
 */
struct refused_options {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the library says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The options.
   *
   * @var struct lstm_pair_options options.
   */
  struct lstm_pair_options options;
};

/**
 * Check the options that a new pair refuses, and a generator that gives a wrong number.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_options(void) {
  static const struct refused_options cases[] = {
    {"a pair without an input", LSTM_BAD_ARGUMENT, {.input_size = 0, .states_size = 1, .class_count = 2}},
    {"a pair without states", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 0, .class_count = 2}},
    {"a pair without classes", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 0}},
    {"an encoder with a negative learning rate", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 2, .learning_rates = {.encoder = -1.0}}},
    {"an encoder with an infinite learning rate", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 2, .learning_rates = {.encoder = INFINITY}}},
    {"a decoder with a negative learning rate", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 2, .learning_rates = {.decoder = -1.0}}},
    {"a decoder with a learning rate that isn't a number", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 2, .learning_rates = {.decoder = NAN}}},
    {"a pair with a negative limit", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 2, .gradient_limit = -1.0}},
    {"a pair with a limit that isn't a number", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .class_count = 2, .gradient_limit = NAN}},
    {"an encoder that is too large", LSTM_TOO_LARGE, {.input_size = SIZE_MAX, .states_size = 1, .class_count = 2}},
    {"a decoder that is too large", LSTM_TOO_LARGE, {.input_size = 1, .states_size = 1, .class_count = SIZE_MAX}},
  };
  double number = 0.5;
  struct unit_test_planned_numbers numbers = {.numbers = &number, .count = 1, .given_count = 0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct lstm_pair *pair = NULL;
    enum lstm_status status = lstm_pair_create(&cases[i].options, unit_test_next_number, &numbers, &pair);
    sample_begin_case("a new pair", cases[i].name);
    failures += sample_check_status("the status", status, cases[i].status);
    failures += unit_test_null("the pair", pair);
    unit_test_end_case();
  }
  const struct lstm_pair_options options = get_options(0.5, 0.5, 1.0);
  struct lstm_pair *pair = sample_create_pair(&options, 1);
  struct lstm_pair *kept = pair;
  enum lstm_status status = lstm_pair_create(NULL, unit_test_next_number, &numbers, &pair);
  lstm_pair_destroy(&kept);
  failures += sample_check_status("a pair without options: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_null("a pair without options", pair);
  status = lstm_pair_create(&options, NULL, NULL, &pair);
  failures += sample_check_status("a pair without a generator: the status", status, LSTM_BAD_ARGUMENT);
  status = lstm_pair_create(&options, unit_test_next_number, &numbers, NULL);
  failures += sample_check_status("a pair without a place: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_size("the refused pairs draw no number", numbers.given_count, 0);
  return failures;
}

/**
 * Use a pair with examples of which one is wrong: nothing that a program sees may change.
 *
 * @param const struct scene *scene
 *   The pair with its questions.
 * @param const char *name
 *   What is wrong.
 * @param const struct lstm_example *wrong
 *   The last example.
 * @param enum lstm_status expected_status
 *   What the pair has to say.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t refuse_example(const struct scene *scene, const char *name, const struct lstm_example *wrong, enum lstm_status expected_status) {
  const struct lstm_example examples[] = {scene->examples[0], *wrong};
  const struct sample_numbers before = sample_pair_weights(scene->pair);
  double loss = SAMPLE_UNTOUCHED;
  struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED, .right_share = SAMPLE_UNTOUCHED};
  enum lstm_status train_status = lstm_pair_train(scene->pair, examples, QUESTION_COUNT, &loss);
  enum lstm_status gradient_status = lstm_pair_compute_gradient(scene->pair, wrong, &loss);
  enum lstm_status measure_status = lstm_pair_measure(scene->pair, examples, QUESTION_COUNT, &measure);
  const struct sample_numbers after = sample_pair_weights(scene->pair);
  unit_test_begin_case(name);
  size_t failures = sample_check_status("the status of a training", train_status, expected_status);
  failures += sample_check_status("the status of a gradient", gradient_status, expected_status);
  failures += sample_check_status("the status of a measure", measure_status, expected_status);
  failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
  failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
  failures += unit_test_report("the measure", "it is as it was", measure.loss == SAMPLE_UNTOUCHED && measure.right_share == SAMPLE_UNTOUCHED);
  unit_test_end_case();
  return failures;
}

/**
 * An example that a pair refuses.
 */
struct wrong_example {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the pair says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The example.
   *
   * @var struct lstm_example example.
   */
  struct lstm_example example;
};

/**
 * Check the questions and the answers that a pair refuses.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_examples(void) {
  const struct lstm_pair_options options = get_options(0.5, 0.5, PARAMETER_NO_LIMIT);
  struct scene scene;
  create_scene(&scene, &options);
  double zeros[8] = {0.0};
  double endless[] = {0.0, (double)INFINITY};
  double no_number[] = {1.0, 0.0, (double)NAN};
  double too_much[] = {1.0, 0.0, 0.5};
  const struct matrix *input = &scene.inputs[1];
  const struct matrix *answer = &scene.answers[1];
  const struct matrix no_rows = {.items = zeros, .row_count = 0, .column_count = CLASS_COUNT};
  const struct matrix no_steps = {.items = zeros, .row_count = 0, .column_count = INPUT_SIZE};
  const struct matrix one_column = {.items = zeros, .row_count = 1, .column_count = 1};
  const struct matrix two_columns = {.items = zeros, .row_count = 1, .column_count = 2};
  const struct matrix three_columns = {.items = zeros, .row_count = 1, .column_count = 3};
  const struct matrix four_columns = {.items = zeros, .row_count = 1, .column_count = 4};
  const struct matrix infinite_question = {.items = endless, .row_count = 1, .column_count = INPUT_SIZE};
  const struct matrix nan_answer = {.items = no_number, .row_count = 1, .column_count = CLASS_COUNT};
  const struct matrix large_answer = {.items = too_much, .row_count = 1, .column_count = CLASS_COUNT};
  const struct matrix empty_question = {.items = NULL, .row_count = 1, .column_count = INPUT_SIZE};
  const struct matrix empty_answer = {.items = NULL, .row_count = 1, .column_count = CLASS_COUNT};
  const struct wrong_example tests[] = {
    {"a missing question", LSTM_BAD_ARGUMENT, {.input = NULL, .expected = answer}},
    {"a question without a step", LSTM_BAD_ARGUMENT, {.input = &no_steps, .expected = answer}},
    {"a question with too few columns", LSTM_BAD_ARGUMENT, {.input = &one_column, .expected = answer}},
    {"a question with too many columns", LSTM_BAD_ARGUMENT, {.input = &three_columns, .expected = answer}},
    {"a question without its array", LSTM_BAD_ARGUMENT, {.input = &empty_question, .expected = answer}},
    {"an infinite question", LSTM_NOT_FINITE, {.input = &infinite_question, .expected = answer}},
    {"a missing answer", LSTM_BAD_ARGUMENT, {.input = input, .expected = NULL}},
    {"an answer without a step", LSTM_BAD_ARGUMENT, {.input = input, .expected = &no_rows}},
    {"an answer with too few columns", LSTM_BAD_ARGUMENT, {.input = input, .expected = &two_columns}},
    {"an answer with too many columns", LSTM_BAD_ARGUMENT, {.input = input, .expected = &four_columns}},
    {"an answer without its array", LSTM_BAD_ARGUMENT, {.input = input, .expected = &empty_answer}},
    {"an answer with a number that isn't one", LSTM_NOT_FINITE, {.input = input, .expected = &nan_answer}},
    {"an answer without a class", LSTM_NO_PROBABILITY, {.input = input, .expected = &three_columns}},
    {"an answer with one and a half classes", LSTM_NO_PROBABILITY, {.input = input, .expected = &large_answer}},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failures += refuse_example(&scene, tests[i].name, &tests[i].example, tests[i].status);
  }
  lstm_pair_destroy(&scene.pair);
  return failures;
}

/**
 * Check the calls of a pair with something missing.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_arguments(void) {
  const struct lstm_pair_options options = get_options(0.5, 0.5, PARAMETER_NO_LIMIT);
  struct scene scene;
  create_scene(&scene, &options);
  struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
  double loss = SAMPLE_UNTOUCHED;
  const enum lstm_status statuses[] = {
    lstm_pair_train(NULL, scene.examples, QUESTION_COUNT, &loss),
    lstm_pair_train(scene.pair, NULL, QUESTION_COUNT, &loss),
    lstm_pair_train(scene.pair, scene.examples, 0, &loss),
    lstm_pair_measure(NULL, scene.examples, QUESTION_COUNT, &measure),
    lstm_pair_measure(scene.pair, NULL, QUESTION_COUNT, &measure),
    lstm_pair_measure(scene.pair, scene.examples, 0, &measure),
    lstm_pair_measure(scene.pair, scene.examples, QUESTION_COUNT, NULL),
    lstm_pair_compute_gradient(NULL, scene.examples, &loss),
    lstm_pair_compute_gradient(scene.pair, NULL, &loss),
    lstm_pair_predict(scene.pair, 1, &scene.inputs[0], NULL),
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); i++) {
    unit_test_begin_numbered_case("something of a pair is missing, call", i);
    failures += sample_check_status("the status", statuses[i], LSTM_BAD_ARGUMENT);
    unit_test_end_case();
  }
  failures += unit_test_report("the calls of a pair with something missing", "the loss and the measure are as they were", loss == SAMPLE_UNTOUCHED && measure.loss == SAMPLE_UNTOUCHED);

  // The questions alone.
  double zeros[3] = {0.0};
  double endless[] = {0.0, (double)NAN};
  const struct matrix no_array = {.items = NULL, .row_count = 1, .column_count = INPUT_SIZE};
  const struct matrix one_column = {.items = zeros, .row_count = 1, .column_count = 1};
  const struct matrix three_columns = {.items = zeros, .row_count = 1, .column_count = 3};
  const struct matrix no_number = {.items = endless, .row_count = 1, .column_count = INPUT_SIZE};
  static const char *const names[] = {"an answer without a pair", "an answer of no step", "an answer without a question", "an answer to a question without its array", "an answer to a question that is too narrow", "an answer to a question that is too wide", "an answer to a question that isn't a number"};
  struct lstm_pair *const pairs[] = {NULL, scene.pair, scene.pair, scene.pair, scene.pair, scene.pair, scene.pair};
  const struct matrix *const questions[] = {&scene.inputs[0], &scene.inputs[0], NULL, &no_array, &one_column, &three_columns, &no_number};
  static const size_t step_counts[] = {1, 0, 1, 1, 1, 1, 1};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    struct matrix other = {.items = zeros, .row_count = 1, .column_count = 1};
    struct matrix *answer = &other;
    enum lstm_status status = lstm_pair_predict(pairs[i], step_counts[i], questions[i], &answer);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, (i == 6) ? LSTM_NOT_FINITE : LSTM_BAD_ARGUMENT);
    failures += unit_test_null("the answer", answer);
    unit_test_end_case();
  }
  const struct sample_numbers after = sample_pair_weights(scene.pair);
  failures += unit_test_identical("the calls of a pair with something missing: the weights", after.items, known_weights, WEIGHT_COUNT);
  lstm_pair_destroy(&scene.pair);
  return failures;
}

/**
 * Check the list of a pair's parameters, and a pair that is gone.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_list_and_end(void) {
  const struct lstm_pair_options options = get_options(0.5, 0.5, PARAMETER_NO_LIMIT);
  struct lstm_pair *pair = sample_create_pair(&options, 1);
  struct parameter_block blocks[18];
  size_t listed_count = lstm_pair_list_parameters(pair, NULL, 0);
  size_t failures = unit_test_size("the blocks of a pair: their number", listed_count, 18);
  listed_count = lstm_pair_list_parameters(pair, blocks, 17);
  failures += unit_test_size("the blocks of a pair: no room for the last one", listed_count, 0);
  listed_count = lstm_pair_list_parameters(NULL, blocks, 18);
  failures += unit_test_size("the blocks of no pair", listed_count, 0);
  lstm_pair_destroy(&pair);
  failures += unit_test_null("a pair that is destroyed", pair);
  lstm_pair_destroy(&pair);
  lstm_pair_destroy(NULL);
  return failures;
}

/**
 * Check results that are too large for a double: a state, an output, a loss, and the new weights of
 * either half.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_results(void) {
  struct lstm_pair_options options = get_options(0.5, 0.5, PARAMETER_NO_LIMIT);
  struct scene scene;
  create_scene(&scene, &options);
  const struct parameter_block gate = sample_pair_block(scene.pair, "encoder, output gate, weight");
  const struct parameter_block bias = sample_pair_block(scene.pair, "output, bias");
  const struct parameter_block output = sample_pair_block(scene.pair, "output, weight");
  const struct lstm_example *example = &scene.examples[1];

  // The question is 0.5 and -1. Two infinite weights have no sum there.
  double kept_weights[] = {gate.values[0], gate.values[1]};
  num_fill((double)INFINITY, gate.values, 2);
  size_t failures = refuse_example(&scene, "states of the encoder that aren't finite", example, LSTM_RESULT_NOT_FINITE);
  struct matrix *answer = NULL;
  enum lstm_status status = lstm_pair_predict(scene.pair, 2, &scene.inputs[1], &answer);
  failures += sample_check_status("an answer from states that aren't finite: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_null("an answer from states that aren't finite", answer);
  num_copy(kept_weights, gate.values, 2);

  // An output that is infinite itself.
  double kept = bias.values[0];
  bias.values[0] = (double)INFINITY;
  failures += refuse_example(&scene, "an infinite output of the decoder", example, LSTM_RESULT_NOT_FINITE);
  status = lstm_pair_predict(scene.pair, 2, &scene.inputs[1], &answer);
  failures += sample_check_status("an answer with an infinite output: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_null("an answer with an infinite output", answer);

  // An output of -infinity. The softmax alone would take it as a class with the probability 0.
  bias.values[0] = -(double)INFINITY;
  failures += refuse_example(&scene, "an output of the decoder of -infinity", example, LSTM_RESULT_NOT_FINITE);
  status = lstm_pair_predict(scene.pair, 2, &scene.inputs[1], &answer);
  failures += sample_check_status("an answer with an output of -infinity: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_null("an answer with an output of -infinity", answer);

  // The right class is impossible: its loss is too large for a double.
  bias.values[0] = DBL_MAX;
  bias.values[1] = -DBL_MAX;
  failures += refuse_example(&scene, "an infinite loss of a pair", example, LSTM_RESULT_NOT_FINITE);
  bias.values[0] = kept;
  bias.values[1] = kept;

  // A learning rate that makes the weights of one half infinite. The other one doesn't change
  // either. Steep output weights make both gradients larger than 1.
  num_scale(1000.0, output.values, output.values, output.count);
  static const char *const names[] = {"an infinite weight of the encoder", "an infinite weight of the decoder"};
  static const struct lstm_pair_rates rates[] = {{.encoder = DBL_MAX, .decoder = 0.5}, {.encoder = 0.5, .decoder = DBL_MAX}};
  const struct sample_numbers before = sample_pair_weights(scene.pair);
  for (size_t i = 0; i < 2; i++) {
    double loss = SAMPLE_UNTOUCHED;
    enum lstm_status rate_status = lstm_pair_set_learning_rates(scene.pair, &rates[i]);
    status = lstm_pair_train(scene.pair, scene.examples, QUESTION_COUNT, &loss);
    const struct sample_numbers after = sample_pair_weights(scene.pair);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status of the learning rate", rate_status, LSTM_OK);
    failures += sample_check_status("the status of the training", status, LSTM_RESULT_NOT_FINITE);
    failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
    failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
    unit_test_end_case();
  }
  lstm_pair_destroy(&scene.pair);
  return failures;
}

/** {@inheritdoc} */
size_t run_pair_unit_tests(void) {
  size_t failures = check_known_values();
  failures += check_right_share();
  failures += check_updates();
  failures += check_infinite_gradients();
  failures += check_equal_classes();
  failures += check_learning_rates();
  failures += check_switched_off();
  failures += check_refused_options();
  failures += check_wrong_examples();
  failures += check_refused_arguments();
  failures += check_list_and_end();
  failures += check_infinite_results();
  return failures;
}
