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
 * @file gradient_unit_tests.c
 * @brief The tests of every gradient: against the numbers of a second program, and against the
 *   slopes of the loss, which libgradientcheck measures.
 */

#include <math.h>
#include <stdbool.h>
#include <gradient_check.h>
#include <num.h>
#include <test.h>
#include "gradient_unit_tests.h"
#include "samples.h"

/**
 * The sizes of the model of the known numbers.
 */
#define INPUT_SIZE 2
#define OUTPUT_SIZE 2
#define STATES_SIZE 2
#define STEP_COUNT 3

/**
 * How many weights and biases it has.
 */
#define WEIGHT_COUNT 46

/**
 * How far a result may be from the one of the second program.
 */
#define TOLERANCE 1e-14

/**
 * How far a value is moved for a slope. Four losses give a slope whose error falls with the fourth
 * power of the step.
 */
#define SLOPE_STEP 1e-3

/**
 * The largest error that a right gradient may have, as a part of the largest slope of its block.
 */
#define ERROR_LIMIT 1e-8

/**
 * The numbers of the tables come from a second program, written in Python with numbers of 60
 * decimal digits. It has no backward pass, so it can't share a mistake with this library's. From
 * the weights, the inputs and the expected outputs below it calculates:
 *
 * - the outputs with the formulas at lstm_cell_forward() in the header, from first states of 0;
 * - the loss: the mean over the steps with an answer, of (y - e)^2, of -(e * log(y) + (1 - e) *
 *   log(1 - y)), each as the mean over the outputs, or of the sum of -e * log(y), with the output y
 *   and the expected e;
 * - the gradient by each weight w as (loss(w + h) - loss(w - h)) / 2h, with h = 1e-20.
 *
 * Each result is then rounded to a double.
 *
 * These are the weights and biases: w_f, b_f, w_i, b_i, w_c, b_c, w_o, b_o, w_y and b_y.
 */
static const double given_weights[] = {
  -0.53, -0.84, -0.45, -0.24, 0.43, -0.88, -0.75, -0.68,
  0.75, -0.29,
  -0.85, 0.38, -0.35, 0.51, -0.28, 0.13, 0.49, -0.43,
  -0.09, 0.65,
  0.77, -0.14, -0.63, 0.22, 0.26, 0.56, -0.81, 0.68,
  0.09, 0.19,
  -0.87, 0.23, -0.57, 0.67, -0.89, 0.08, -0.79, 0.83,
  0.31, 0.03,
  -0.26, 0.28, 0.71, -0.59,
  0.52, 0.7,
};

/**
 * The sequence of the known numbers.
 */
static double given_inputs[STEP_COUNT * INPUT_SIZE] = {0.5, -1.0, 1.5, 0.25, -0.75, 2.0};

/**
 * What the second program gives for the weights and the sequence above.
 */
struct known_case {

  /**
   * What the case shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The kind of output.
   *
   * @var enum lstm_output output.
   */
  enum lstm_output output;

  /**
   * The first step with an expected output. All steps behind it have one too.
   *
   * @var size_t first_answer.
   */
  size_t first_answer;

  /**
   * The expected outputs, a row for each step. Those before first_answer aren't used.
   *
   * @var double expected[STEP_COUNT * OUTPUT_SIZE].
   */
  double expected[STEP_COUNT * OUTPUT_SIZE];

  /**
   * The output of each step.
   *
   * @var double shown[STEP_COUNT * OUTPUT_SIZE].
   */
  double shown[STEP_COUNT * OUTPUT_SIZE];

  /**
   * The loss.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The gradient by each weight and each bias, in the order of the list.
   *
   * @var double gradient[WEIGHT_COUNT].
   */
  double gradient[WEIGHT_COUNT];
};

/**
 * The cases.
 */
static const struct known_case known_cases[] = {
  {
    .name = "numbers",
    .output = LSTM_OUTPUT_NUMBER,
    .first_answer = 0,
    .expected = {0.3, -0.6, 1.1, 0.2, -0.4, 0.9},
    .shown = {0.4883835308883754, 0.7771485676765768, 0.5172893442578005, 0.7159768066543286, 0.7142083291118957, 0.2373850131283687},
    .loss = 0.7030548544955892,
    .gradient = {0.0059999397143378295, -0.019120538048529465, -0.0006471161396173128, -0.00042631782118587733, -0.0008900209690430933, 0.004245557939486941, 0.00015950745859997207, 7.835605552067694e-05, -0.01020276583814905, 0.002508225464476927, -0.011322809774093962, 0.023702183990760524, 0.0010246731203000952, 0.001059527466210695, -0.01227868469549686, 0.02734367509299346, 0.0009503477611487552, 0.000914708662352928, 0.029549902231368524, 0.020840098164074304, 0.06638920821956476, -0.1745785450264349, -0.004842229468521076, -0.003622063266384458, -0.05937166814758402, 0.11790831917965776, 0.0016372165826134862, 0.0017878419563637602, -0.05250496963413901, -0.031138395452904356, 0.0055191877759686835, 0.022482992507796187, 0.0015361774432608134, 0.0003867828902052473, -0.022987553838778707, 0.044990272177227765, 0.0014329656392135428, 0.0015743561852812368, 0.036035837578635814, 0.031124192148353106, -0.130514833002479, 0.13120294528214543, 0.11342379174595994, -0.10137381253435164, 0.2399604014193572, 0.41017012915309137},
  },
  {
    .name = "yes or no",
    .output = LSTM_OUTPUT_YES_NO,
    .first_answer = 0,
    .expected = {1.0, 0.0, 0.0, 0.0, 1.0, 1.0},
    .shown = {0.6197255596665423, 0.6850652398570903, 0.6265137061983697, 0.6717204680125926, 0.6713303789877, 0.559069126584833},
    .loss = 0.7854346896534233,
    .gradient = {0.0013065400031051877, -0.0027945201931697805, -7.920739531010078e-05, -7.814787427003683e-05, 7.122316005184053e-05, 0.0005373271347741327, 2.676557871480597e-05, 3.1378550730253437e-06, -0.0012552864091601341, 0.0004183926535945159, 0.0010567733226016516, 0.0011414400277071624, 0.00021527617016631358, 0.00010848142620714738, -0.0015354734548842248, 0.0018975453919409721, 8.354972121142626e-05, 0.0001337824530816265, 0.008022095615929764, 0.003285185065861874, 0.013043564970928255, -0.030779468568460606, -0.0006936585776284865, -0.0005676149044835982, -0.01533305484755346, 0.026171763487126697, 0.00010799437097908913, 0.0002849578930406773, -0.0026154084992049513, -0.01748531911216274, 0.0037246659209388415, 0.0017466445682438828, 0.00031344410432811273, -9.733368135217299e-06, -0.0029133953148079788, 0.003415243110472869, 0.0001255383450510167, 0.00022541371316558176, 0.00862101128445657, 0.004804904714868898, 0.02053270277871989, -0.012782553256170202, 0.03869957179900566, -0.029012656614595365, -0.013738392524564678, 0.152642472409086},
  },
  {
    .name = "classes",
    .output = LSTM_OUTPUT_CLASS,
    .first_answer = 0,
    .expected = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
    .shown = {0.4283062333555578, 0.5716937666444422, 0.45049089870116776, 0.5495091012988322, 0.6169974670403683, 0.38300253295963177},
    .loss = 0.8021201531690689,
    .gradient = {0.0005877434053580544, -0.015743485369981765, -0.000688537069594089, -0.00019054759512212023, -0.003146894210651058, 0.0028309281320479038, 1.5008116338425197e-05, 0.00014639141248032973, -0.010790365842535647, 0.000270595585401861, -0.02653612542251794, 0.02253115472377399, 0.00017995696968925462, 0.001342172289253205, -0.0007782363246666249, 0.024607197636965176, 0.001143752803323184, 0.0003597445398981297, 0.00732914842641952, 0.020235770960693174, 0.03929247174849169, -0.12735629047055821, -0.004129303915278452, -0.0025949357924245097, -0.006720523535744012, 0.0738315742851876, 0.0024695394425311816, 0.0003771487659251386, -0.057533147974276215, 0.01590291091998883, -0.016380098972011346, 0.01683193006363866, 0.00036395764726007246, 0.0009897608546527554, -0.003390086527305286, 0.03788273621025186, 0.001730707976111567, 0.0006864852572415534, 0.01296440914142202, 0.03249407847148025, -0.07058844048162821, 0.09716770968757298, 0.07058844048162821, -0.09716770968757298, 0.16526486636569793, -0.16526486636569793},
  },
  {
    .name = "one answer, at the last step",
    .output = LSTM_OUTPUT_YES_NO,
    .first_answer = 2,
    .expected = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0},
    .shown = {0.6197255596665423, 0.6850652398570903, 0.6265137061983697, 0.6717204680125926, 0.6713303789877, 0.559069126584833},
    .loss = 0.6086805302710737,
    .gradient = {-0.003319877305658143, 0.018599476469089823, 0.0007195131759157255, 0.00032191583585414256, 0.0021902421455650962, -0.0035906423596593767, -8.347370744552506e-05, -0.00011926942888615515, 0.011306364477035404, -0.0013320851935669582, 0.026873350594545414, -0.03661300278895177, -0.0006129837297086201, -0.0013022733015113812, 0.008453615179294528, -0.031194732046687733, -0.0010909003472420492, -0.0006327611667697146, -0.007101103891103237, -0.01671399098009702, -0.04505615856341626, 0.13907258750582757, 0.004792550707472244, 0.003299366133701277, 0.00958510249741087, -0.052775751788996066, -0.0021603533747631062, -0.001053238604248206, 0.0806160292788564, -0.03855477194305896, 0.011703052788631988, -0.030845985223282, -0.0009734246740313979, -0.000764374551824934, 0.01619261357550849, -0.0494319437062609, -0.0016483407706239005, -0.001126973720572078, -0.015447025969413435, -0.025988906024935334, 0.05411205834803614, -0.0637359064029643, -0.09204495719795149, 0.10841518426634389, -0.16433481050614998, 0.2795345632924165},
  },
};

/**
 * Compare a model with the numbers of the second program.
 *
 * @param const struct known_case *known
 *   The numbers.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_known_case(const struct known_case *known) {
  const struct lstm_model_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = OUTPUT_SIZE, .output = known->output, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct lstm_model *model = sample_create_model(&options, 1);
  sample_set_model(model, given_weights);
  double answers[STEP_COUNT * OUTPUT_SIZE];
  num_copy(known->expected, answers, STEP_COUNT * OUTPUT_SIZE);
  const struct matrix input = {.items = given_inputs, .row_count = STEP_COUNT, .column_count = INPUT_SIZE};
  const struct matrix expected = {.items = &answers[known->first_answer * OUTPUT_SIZE], .row_count = STEP_COUNT - known->first_answer, .column_count = OUTPUT_SIZE};
  const struct lstm_example example = {.input = &input, .expected = &expected};
  double loss = SAMPLE_UNTOUCHED;
  struct matrix *shown = NULL;
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  enum lstm_status gradient_status = lstm_model_compute_gradient(model, &example, &loss);
  const struct sample_numbers gradient = sample_model_gradient(model);
  const struct sample_numbers weights = sample_model_weights(model);
  enum lstm_status status = lstm_model_predict(model, &input, &shown);
  unit_test_begin_case(known->name);
  size_t failures = sample_check_status("the status of the gradient", gradient_status, LSTM_OK);
  failures += sample_check_status("the status of the prediction", status, LSTM_OK);
  failures += unit_test_close_value("the loss", tolerance, loss, known->loss);
  failures += unit_test_size("the numbers of the gradient", gradient.count, WEIGHT_COUNT);
  failures += unit_test_close_array("the gradient", tolerance, gradient.items, known->gradient, gradient.count);
  failures += unit_test_identical("the weights after it are as before", weights.items, given_weights, weights.count);
  failures += unit_test_report("the prediction", "it is there", shown != NULL);
  if (shown != NULL) {
    failures += unit_test_close_array("the output of each step", tolerance, shown->items, known->shown, STEP_COUNT * OUTPUT_SIZE);
  }
  unit_test_end_case();
  matrix_destroy(&shown);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Compare a gradient with the slopes of the loss.
 *
 * @param const char *name
 *   Whose gradient it is.
 * @param const struct parameter_block *blocks
 *   The blocks, whose values are moved and come back.
 * @param size_t block_count
 *   How many there are.
 * @param gradient_check_loss_function calculate
 *   What calculates the loss.
 * @param void *context
 *   What it gets.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t compare_slopes(const char *name, const struct parameter_block *blocks, size_t block_count, gradient_check_loss_function calculate, void *context) {
  const struct gradient_check_loss loss = {.calculate = calculate, .context = context, .formula = GRADIENT_CHECK_FOUR_LOSSES, .step = SLOPE_STEP, .error_limit = ERROR_LIMIT};
  struct gradient_check_result result;
  enum gradient_check_status status = gradient_check_list(blocks, block_count, &loss, &result);
  const char *status_text = gradient_check_status_text(status);
  const char *right_text = gradient_check_status_text(GRADIENT_CHECK_OK);
  return unit_test_text(name, status_text, right_text);
}

/**
 * Mark the two blocks of the forget gate of the first cell in a list, which come first: it has no
 * effect when the cell runs a single step from a memory of 0, because there is nothing to forget.
 *
 * @param struct parameter_block *blocks
 *   The list.
 * @param size_t step_count
 *   How many steps the cell runs.
 */
static void mark_forget_gate(struct parameter_block *blocks, size_t step_count) {
  blocks[0].is_without_effect = (step_count == 1);
  blocks[1].is_without_effect = (step_count == 1);
}

/**
 * A model with one example.
 */
struct model_place {

  /**
   * The model.
   *
   * @var struct lstm_model *model.
   */
  struct lstm_model *model;

  /**
   * The example.
   *
   * @var struct lstm_example example.
   */
  struct lstm_example example;
};

/**
 * Calculate the loss of a model, and write no gradient.
 *
 * @param void *context
 *   The struct model_place.
 *
 * @return double
 *   The loss, or NaN after a refusal.
 */
static double calculate_model_loss(void *context) {
  const struct model_place *place = context;
  struct lstm_measure measure = {.loss = NAN};
  enum lstm_status status = lstm_model_measure(place->model, &place->example, 1, &measure);
  return (status == LSTM_OK) ? measure.loss : (double)NAN;
}

/**
 * The sizes of a model and of its example.
 */
struct slope_case {

  /**
   * What the case shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many outputs the model has.
   *
   * @var size_t output_size.
   */
  size_t output_size;

  /**
   * How many steps the sequence has.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * How many of the last ones have an expected output.
   *
   * @var size_t answer_count.
   */
  size_t answer_count;
};

/**
 * Compare the gradient of a model with the slopes of its loss.
 *
 * @param const struct slope_case *sizes
 *   The sizes.
 * @param enum lstm_output output
 *   The kind of output.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_model_slopes(const struct slope_case *sizes, enum lstm_output output) {
  static const char *const names[] = {"numbers", "yes or no", "classes"};
  const struct lstm_model_options options = {.input_size = 2, .states_size = 3, .output_size = sizes->output_size, .output = output, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct prng prng = prng_start(7);
  struct matrix *input = sample_draw_steps(&prng, sizes->step_count, 2);
  struct matrix *expected = sample_draw_answers(&prng, output, sizes->answer_count, sizes->output_size);
  struct model_place place = {.model = sample_create_model(&options, 8), .example = {.input = input, .expected = expected}};
  enum lstm_status status = lstm_model_compute_gradient(place.model, &place.example, NULL);
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_model_list_parameters(place.model, blocks, SAMPLE_MOST_BLOCKS);
  mark_forget_gate(blocks, sizes->step_count);
  sample_begin_case(sizes->name, names[output]);
  size_t failures = sample_check_status("the status of the gradient", status, LSTM_OK);
  failures += compare_slopes("the gradient and the slopes of the loss", blocks, block_count, calculate_model_loss, &place);
  unit_test_end_case();
  lstm_model_destroy(&place.model);
  matrix_destroy(&input);
  matrix_destroy(&expected);
  return failures;
}

/**
 * Compare the gradients of models of several sizes with the slopes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_models(void) {
  // With one class, a model is always sure and right, and has no gradient.
  static const struct slope_case cases[] = {
    {"2 outputs, 1 step", 2, 1, 1},
    {"2 outputs, 2 steps", 2, 2, 2},
    {"2 outputs, 7 steps", 2, 7, 7},
    {"3 outputs, 1 step", 3, 1, 1},
    {"3 outputs, 2 steps", 3, 2, 2},
    {"3 outputs, 7 steps", 3, 7, 7},
    {"3 outputs, 7 steps, and an answer to the last 2", 3, 7, 2},
  };
  static const struct slope_case single_cases[] = {
    {"1 output, 1 step", 1, 1, 1},
    {"1 output, 2 steps", 1, 2, 2},
    {"1 output, 7 steps", 1, 7, 7},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_model_slopes(&cases[i], LSTM_OUTPUT_NUMBER);
    failures += check_model_slopes(&cases[i], LSTM_OUTPUT_YES_NO);
    failures += check_model_slopes(&cases[i], LSTM_OUTPUT_CLASS);
  }
  for (size_t i = 0; i < sizeof(single_cases) / sizeof(single_cases[0]); i++) {
    failures += check_model_slopes(&single_cases[i], LSTM_OUTPUT_NUMBER);
    failures += check_model_slopes(&single_cases[i], LSTM_OUTPUT_YES_NO);
  }
  return failures;
}

/**
 * Check that a model with a single class has the loss 0 and no gradient.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_single_class(void) {
  const struct lstm_model_options options = {.input_size = 2, .states_size = 3, .output_size = 1, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct lstm_model *model = sample_create_model(&options, 9);
  double steps[] = {0.5, -0.25, 1.0, 0.75};
  double classes[] = {1.0, 1.0};
  const struct matrix input = {.items = steps, .row_count = 2, .column_count = 2};
  const struct matrix expected = {.items = classes, .row_count = 2, .column_count = 1};
  const struct lstm_example example = {.input = &input, .expected = &expected};
  double loss = SAMPLE_UNTOUCHED;
  enum lstm_status status = lstm_model_compute_gradient(model, &example, &loss);
  const struct sample_numbers gradient = sample_model_gradient(model);
  double largest = num_largest_magnitude(gradient.items, gradient.count);
  lstm_model_destroy(&model);
  size_t failures = sample_check_status("a single class: the status", status, LSTM_OK);
  failures += unit_test_value("a single class: the loss", loss, 0.0);
  return failures + unit_test_value("a single class: the largest number of the gradient", largest, 0.0);
}

/**
 * A pair with one question.
 */
struct pair_place {

  /**
   * The pair.
   *
   * @var struct lstm_pair *pair.
   */
  struct lstm_pair *pair;

  /**
   * The question and its answer.
   *
   * @var struct lstm_example example.
   */
  struct lstm_example example;
};

/**
 * Calculate the loss of a pair, and write no gradient.
 *
 * @param void *context
 *   The struct pair_place.
 *
 * @return double
 *   The loss, or NaN after a refusal.
 */
static double calculate_pair_loss(void *context) {
  const struct pair_place *place = context;
  struct lstm_measure measure = {.loss = NAN};
  enum lstm_status status = lstm_pair_measure(place->pair, &place->example, 1, &measure);
  return (status == LSTM_OK) ? measure.loss : (double)NAN;
}

/**
 * Compare the gradient of a pair with the slopes of its loss, for a question that is longer than
 * its answer, and for one that is shorter.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_pairs(void) {
  static const char *const names[] = {"a question of 1 step and an answer of 4", "a question of 5 steps and an answer of 2", "one step each"};
  static const size_t question_steps[] = {1, 5, 1};
  static const size_t answer_steps[] = {4, 2, 1};
  const struct lstm_pair_options options = {.input_size = 2, .states_size = 3, .class_count = 3, .learning_rates = {.encoder = 0.5, .decoder = 0.5}, .gradient_limit = 1.0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    struct prng prng = prng_start(10 + i);
    struct matrix *question = sample_draw_steps(&prng, question_steps[i], 2);
    struct matrix *answer = sample_draw_answers(&prng, LSTM_OUTPUT_CLASS, answer_steps[i], 3);
    struct pair_place place = {.pair = sample_create_pair(&options, 11), .example = {.input = question, .expected = answer}};
    enum lstm_status status = lstm_pair_compute_gradient(place.pair, &place.example, NULL);
    struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
    size_t block_count = lstm_pair_list_parameters(place.pair, blocks, SAMPLE_MOST_BLOCKS);
    mark_forget_gate(blocks, question_steps[i]);

    // The decoder reads zeros at its first step. So after one step its weights for the classes
    // have no gradient yet, but those for the states have one.
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status of the gradient", status, LSTM_OK);
    failures += compare_slopes("the gradient and the slopes of the loss", blocks, block_count, calculate_pair_loss, &place);
    unit_test_end_case();
    lstm_pair_destroy(&place.pair);
    matrix_destroy(&question);
    matrix_destroy(&answer);
  }
  return failures;
}

/**
 * The sizes of the cell whose own gradients are checked.
 */
#define CELL_INPUTS 2
#define CELL_STATES 3
#define CELL_STEPS 5

/**
 * A cell with a loss of its own: each of its results times a factor, added up.
 */
struct cell_place {

  /**
   * The cell.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * The sequence, and then the two states that it starts from.
   *
   * @var double values[(CELL_STEPS * CELL_INPUTS) + (2 * CELL_STATES)].
   */
  double values[(CELL_STEPS * CELL_INPUTS) + (2 * CELL_STATES)];

  /**
   * The gradient by them.
   *
   * @var double gradient[(CELL_STEPS * CELL_INPUTS) + (2 * CELL_STATES)].
   */
  double gradient[(CELL_STEPS * CELL_INPUTS) + (2 * CELL_STATES)];

  /**
   * The factors of the hidden states, a row for each step, and then those of the two last states.
   * They are the gradient by these results.
   *
   * @var double factors[(CELL_STEPS + 2) * CELL_STATES].
   */
  double factors[(CELL_STEPS + 2) * CELL_STATES];
};

/**
 * Give a list of 2 * CELL_STATES numbers as two states.
 *
 * @param double *numbers
 *   The numbers.
 * @param struct vector *vectors_out
 *   Receives the two vectors.
 *
 * @return struct lstm_states
 *   The states, which are those of the vectors.
 */
static struct lstm_states view_states(double *numbers, struct vector *vectors_out) {
  vectors_out[0] = (struct vector){.items = numbers, .count = CELL_STATES};
  vectors_out[1] = (struct vector){.items = &numbers[CELL_STATES], .count = CELL_STATES};
  const struct lstm_states states = {.hidden_state = &vectors_out[0], .cell_state = &vectors_out[1]};
  return states;
}

/**
 * Run the sequence of a cell, in pieces of some steps.
 *
 * @param struct cell_place *place
 *   The cell with its sequence.
 * @param size_t first_step
 *   The first step of the piece.
 * @param size_t step_count
 *   How many steps it has.
 * @param double *states
 *   The two states before the piece, which become those after it.
 * @param double *hidden_states_out
 *   Receives a row for each step.
 *
 * @return enum lstm_status
 *   The status of the cell.
 */
static enum lstm_status run_piece(struct cell_place *place, size_t first_step, size_t step_count, double *states, double *hidden_states_out) {
  struct vector vectors[2];
  struct lstm_states both = view_states(states, vectors);
  const struct matrix input = {.items = &place->values[first_step * CELL_INPUTS], .row_count = step_count, .column_count = CELL_INPUTS};
  struct matrix hidden_states = {.items = hidden_states_out, .row_count = step_count, .column_count = CELL_STATES};
  const struct lstm_forward_pass pass = {.input = &input, .first_states = &both, .last_states = &both, .hidden_states = &hidden_states};
  return lstm_cell_forward(place->cell, &pass);
}

/**
 * Calculate the loss of a cell.
 *
 * @param void *context
 *   The struct cell_place.
 *
 * @return double
 *   The sum, or NaN after a refusal.
 */
static double calculate_cell_loss(void *context) {
  struct cell_place *place = context;
  double states[2 * CELL_STATES];
  double hidden_states[CELL_STEPS * CELL_STATES];
  num_copy(&place->values[CELL_STEPS * CELL_INPUTS], states, 2 * CELL_STATES);
  enum lstm_status status = run_piece(place, 0, CELL_STEPS, states, hidden_states);
  double sum = num_sum_products(0.0, place->factors, hidden_states, CELL_STEPS * CELL_STATES);
  sum = num_sum_products(sum, &place->factors[CELL_STEPS * CELL_STATES], states, 2 * CELL_STATES);
  return (status == LSTM_OK) ? sum : (double)NAN;
}

/**
 * Send the gradient of a piece back. The gradient by the states goes in and comes out in the same
 * place.
 *
 * @param struct cell_place *place
 *   The cell, after run_piece() with the same steps.
 * @param size_t first_step
 *   The first step of the piece.
 * @param size_t step_count
 *   How many steps it has.
 * @param double *d_states
 *   The gradient by the two states after the piece, which becomes that by the states before it.
 *
 * @return enum lstm_status
 *   The status of the cell.
 */
static enum lstm_status go_back(struct cell_place *place, size_t first_step, size_t step_count, double *d_states) {
  struct vector vectors[2];
  struct lstm_states both = view_states(d_states, vectors);
  const struct matrix d_hidden_states = {.items = &place->factors[first_step * CELL_STATES], .row_count = step_count, .column_count = CELL_STATES};
  struct matrix d_input = {.items = &place->gradient[first_step * CELL_INPUTS], .row_count = step_count, .column_count = CELL_INPUTS};
  const struct lstm_backward_pass pass = {.d_hidden_states = &d_hidden_states, .d_last_states = &both, .d_first_states = &both, .d_input = &d_input};
  return lstm_cell_backward(place->cell, &pass);
}

/**
 * Check every gradient that a cell gives: by its parameters, by its input, and by the two states
 * before the first step. Then the sequence goes through in two pieces, and gives the same ones.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_cell(void) {
  const struct lstm_cell_shape shape = {.input_size = CELL_INPUTS, .states_size = CELL_STATES};
  struct prng prng = prng_start(13);
  struct cell_place place = {.cell = sample_create_cell(&shape, 14)};
  enum prng_status draw_status = prng_fill_between(prng_uniform, &prng, -1.0, 1.0, place.values, (CELL_STEPS * CELL_INPUTS) + (2 * CELL_STATES));
  size_t failures = unit_test_report("the values of a cell", "they are drawn", draw_status == PRNG_OK);
  draw_status = prng_fill_between(prng_uniform, &prng, -1.0, 1.0, place.factors, (CELL_STEPS + 2) * CELL_STATES);
  failures += unit_test_report("the factors of a cell", "they are drawn", draw_status == PRNG_OK);

  // The whole sequence.
  double *d_states = &place.gradient[CELL_STEPS * CELL_INPUTS];
  double first_loss = calculate_cell_loss(&place);
  num_copy(&place.factors[CELL_STEPS * CELL_STATES], d_states, 2 * CELL_STATES);
  enum lstm_status status = go_back(&place, 0, CELL_STEPS, d_states);
  bool has_loss = num_is_finite(first_loss);
  failures += unit_test_report("a cell", "its sequence runs", has_loss);
  failures += sample_check_status("a cell: the status of the gradient", status, LSTM_OK);
  struct parameter_block blocks[10];
  size_t block_count = lstm_cell_list_parameters(place.cell, blocks, 8);
  blocks[8] = (struct parameter_block){.name = "the input", .values = place.values, .gradient = place.gradient, .count = CELL_STEPS * CELL_INPUTS};
  blocks[9] = (struct parameter_block){.name = "the first states", .values = &place.values[CELL_STEPS * CELL_INPUTS], .gradient = d_states, .count = 2 * CELL_STATES};
  failures += unit_test_size("a cell: its blocks", block_count, 8);
  failures += compare_slopes("a cell: the gradients and the slopes", blocks, 10, calculate_cell_loss, &place);

  // The first two steps and the last three. A cell keeps one sequence, so the first piece runs once
  // more before it goes back.
  double whole[sizeof(place.gradient) / sizeof(place.gradient[0])];
  double whole_sums[8];
  double pieces_sums[8];
  for (size_t i = 0; i < block_count; i++) {
    whole_sums[i] = num_sum(blocks[i].gradient, blocks[i].count);
  }
  num_copy(place.gradient, whole, sizeof(whole) / sizeof(whole[0]));
  double states[2 * CELL_STATES];
  double hidden_states[CELL_STEPS * CELL_STATES];
  num_copy(&place.values[CELL_STEPS * CELL_INPUTS], states, 2 * CELL_STATES);
  num_copy(&place.factors[CELL_STEPS * CELL_STATES], d_states, 2 * CELL_STATES);
  enum lstm_status first_status = run_piece(&place, 0, 2, states, hidden_states);
  enum lstm_status last_status = run_piece(&place, 2, 3, states, hidden_states);
  status = go_back(&place, 2, 3, d_states);
  failures += unit_test_report("a sequence in two pieces", "the last one goes back", first_status == LSTM_OK && last_status == LSTM_OK && status == LSTM_OK);
  for (size_t i = 0; i < block_count; i++) {
    pieces_sums[i] = num_sum(blocks[i].gradient, blocks[i].count);
  }
  num_copy(&place.values[CELL_STEPS * CELL_INPUTS], states, 2 * CELL_STATES);
  first_status = run_piece(&place, 0, 2, states, hidden_states);
  status = go_back(&place, 0, 2, d_states);
  failures += unit_test_report("a sequence in two pieces", "the first one goes back", first_status == LSTM_OK && status == LSTM_OK);
  for (size_t i = 0; i < block_count; i++) {
    pieces_sums[i] += num_sum(blocks[i].gradient, blocks[i].count);
  }
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  failures += unit_test_identical("a sequence in two pieces: the gradients by the input and the first states", place.gradient, whole, sizeof(whole) / sizeof(whole[0]));
  failures += unit_test_close_array("a sequence in two pieces: the gradient of each block", tolerance, pieces_sums, whole_sums, block_count);
  lstm_cell_destroy(&place.cell);
  return failures;
}

/** {@inheritdoc} */
size_t run_gradient_unit_tests(void) {
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(known_cases) / sizeof(known_cases[0]); i++) {
    failures += check_known_case(&known_cases[i]);
  }
  failures += check_models();
  failures += check_single_class();
  failures += check_pairs();
  failures += check_cell();
  return failures;
}
