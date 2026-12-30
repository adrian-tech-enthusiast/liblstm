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
 * @file lstm_gradient_unit_tests.c
 * @brief The tests of the gradient: against numbers that are known, against small differences of
 *   the loss, and at its limit.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_cell_parameters.h"
#include "../src/lstm_gradient_limit.h"
#include "lstm_gradient_unit_tests.h"
#include "test_sequence.h"

/**
 * The sizes of the cell whose numbers come from the second program.
 */
#define INPUT_SIZE 2
#define OUTPUT_SIZE 2
#define STATES_SIZE 2
#define STEP_COUNT 3

/**
 * How many weights and biases that cell has: three gates and a candidate with 2 x 4 weights and 2
 * biases, and an output with 2 x 2 weights and 2 biases.
 */
#define PARAMS_COUNT 46

/**
 * How far a result may be from the second program's. All of them are smaller than 1.
 */
#define TOLERANCE 1e-14

/**
 * The most numbers of one block of weights here: 3 states, each with 2 inputs and 3 states before.
 */
#define LARGEST_BLOCK 15

/**
 * The step of the finite differences.
 */
#define DIFFERENCE_STEP 1e-3

/**
 * How far a gradient may be from its finite difference, relative to it.
 */
#define RELATIVE_TOLERANCE 1e-6

/**
 * The error of the finite difference itself: a loss near 1 is rounded to about 1e-16, and divided
 * by the step.
 */
#define DIFFERENCE_NOISE 1e-12

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 128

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
 * The inputs of the three steps.
 */
static const double given_inputs[] = {
  0.5, -1.0,
  1.5, 0.25,
  -0.75, 2.0,
};

/**
 * What the second program gave for one kind of output.
 */
struct known_case {

  /**
   * The kind, for the pass or fail line.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The kind of output.
   *
   * @var enum lstm_output kind.
   */
  enum lstm_output kind;

  /**
   * The first step with an expected output.
   *
   * @var int first_answer.
   */
  int first_answer;

  /**
   * The expected outputs of the three steps.
   *
   * @var double expected[STEP_COUNT * OUTPUT_SIZE].
   */
  double expected[STEP_COUNT * OUTPUT_SIZE];

  /**
   * The outputs of the three steps.
   *
   * @var double outputs[STEP_COUNT * OUTPUT_SIZE].
   */
  double outputs[STEP_COUNT * OUTPUT_SIZE];

  /**
   * The loss.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The gradient, in the order of the weights.
   *
   * @var double gradient[PARAMS_COUNT].
   */
  double gradient[PARAMS_COUNT];
};

/**
 * The cases.
 */
static const struct known_case known_cases[] = {
  {
    .name = "numbers",
    .kind = LSTM_OUTPUT_NUMBER,
    .first_answer = 0,
    .expected = {0.3, -0.6, 1.1, 0.2, -0.4, 0.9},
    .outputs = {0.4883835308883754, 0.7771485676765768, 0.5172893442578005, 0.7159768066543286, 0.7142083291118957, 0.2373850131283687},
    .loss = 0.7030548544955892,
    .gradient = {0.0059999397143378295, -0.019120538048529465, -0.0006471161396173128, -0.00042631782118587733, -0.0008900209690430933, 0.004245557939486941, 0.00015950745859997207, 7.835605552067694e-05, -0.01020276583814905, 0.002508225464476927, -0.011322809774093962, 0.023702183990760524, 0.0010246731203000952, 0.001059527466210695, -0.01227868469549686, 0.02734367509299346, 0.0009503477611487552, 0.000914708662352928, 0.029549902231368524, 0.020840098164074304, 0.06638920821956476, -0.1745785450264349, -0.004842229468521076, -0.003622063266384458, -0.05937166814758402, 0.11790831917965776, 0.0016372165826134862, 0.0017878419563637602, -0.05250496963413901, -0.031138395452904356, 0.0055191877759686835, 0.022482992507796187, 0.0015361774432608134, 0.0003867828902052473, -0.022987553838778707, 0.044990272177227765, 0.0014329656392135428, 0.0015743561852812368, 0.036035837578635814, 0.031124192148353106, -0.130514833002479, 0.13120294528214543, 0.11342379174595994, -0.10137381253435164, 0.2399604014193572, 0.41017012915309137},
  },
  {
    .name = "yes or no",
    .kind = LSTM_OUTPUT_YES_NO,
    .first_answer = 0,
    .expected = {1.0, 0.0, 0.0, 0.0, 1.0, 1.0},
    .outputs = {0.6197255596665423, 0.6850652398570903, 0.6265137061983697, 0.6717204680125926, 0.6713303789877, 0.559069126584833},
    .loss = 0.7854346896534233,
    .gradient = {0.0013065400031051877, -0.0027945201931697805, -7.920739531010078e-05, -7.814787427003683e-05, 7.122316005184053e-05, 0.0005373271347741327, 2.676557871480597e-05, 3.1378550730253437e-06, -0.0012552864091601341, 0.0004183926535945159, 0.0010567733226016516, 0.0011414400277071624, 0.00021527617016631358, 0.00010848142620714738, -0.0015354734548842248, 0.0018975453919409721, 8.354972121142626e-05, 0.0001337824530816265, 0.008022095615929764, 0.003285185065861874, 0.013043564970928255, -0.030779468568460606, -0.0006936585776284865, -0.0005676149044835982, -0.01533305484755346, 0.026171763487126697, 0.00010799437097908913, 0.0002849578930406773, -0.0026154084992049513, -0.01748531911216274, 0.0037246659209388415, 0.0017466445682438828, 0.00031344410432811273, -9.733368135217299e-06, -0.0029133953148079788, 0.003415243110472869, 0.0001255383450510167, 0.00022541371316558176, 0.00862101128445657, 0.004804904714868898, 0.02053270277871989, -0.012782553256170202, 0.03869957179900566, -0.029012656614595365, -0.013738392524564678, 0.152642472409086},
  },
  {
    .name = "classes",
    .kind = LSTM_OUTPUT_CLASS,
    .first_answer = 0,
    .expected = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
    .outputs = {0.4283062333555578, 0.5716937666444422, 0.45049089870116776, 0.5495091012988322, 0.6169974670403683, 0.38300253295963177},
    .loss = 0.8021201531690689,
    .gradient = {0.0005877434053580544, -0.015743485369981765, -0.000688537069594089, -0.00019054759512212023, -0.003146894210651058, 0.0028309281320479038, 1.5008116338425197e-05, 0.00014639141248032973, -0.010790365842535647, 0.000270595585401861, -0.02653612542251794, 0.02253115472377399, 0.00017995696968925462, 0.001342172289253205, -0.0007782363246666249, 0.024607197636965176, 0.001143752803323184, 0.0003597445398981297, 0.00732914842641952, 0.020235770960693174, 0.03929247174849169, -0.12735629047055821, -0.004129303915278452, -0.0025949357924245097, -0.006720523535744012, 0.0738315742851876, 0.0024695394425311816, 0.0003771487659251386, -0.057533147974276215, 0.01590291091998883, -0.016380098972011346, 0.01683193006363866, 0.00036395764726007246, 0.0009897608546527554, -0.003390086527305286, 0.03788273621025186, 0.001730707976111567, 0.0006864852572415534, 0.01296440914142202, 0.03249407847148025, -0.07058844048162821, 0.09716770968757298, 0.07058844048162821, -0.09716770968757298, 0.16526486636569793, -0.16526486636569793},
  },
  {
    .name = "one answer, at the last step",
    .kind = LSTM_OUTPUT_YES_NO,
    .first_answer = 2,
    .expected = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0},
    .outputs = {0.6197255596665423, 0.6850652398570903, 0.6265137061983697, 0.6717204680125926, 0.6713303789877, 0.559069126584833},
    .loss = 0.6086805302710737,
    .gradient = {-0.003319877305658143, 0.018599476469089823, 0.0007195131759157255, 0.00032191583585414256, 0.0021902421455650962, -0.0035906423596593767, -8.347370744552506e-05, -0.00011926942888615515, 0.011306364477035404, -0.0013320851935669582, 0.026873350594545414, -0.03661300278895177, -0.0006129837297086201, -0.0013022733015113812, 0.008453615179294528, -0.031194732046687733, -0.0010909003472420492, -0.0006327611667697146, -0.007101103891103237, -0.01671399098009702, -0.04505615856341626, 0.13907258750582757, 0.004792550707472244, 0.003299366133701277, 0.00958510249741087, -0.052775751788996066, -0.0021603533747631062, -0.001053238604248206, 0.0806160292788564, -0.03855477194305896, 0.011703052788631988, -0.030845985223282, -0.0009734246740313979, -0.000764374551824934, 0.01619261357550849, -0.0494319437062609, -0.0016483407706239005, -0.001126973720572078, -0.015447025969413435, -0.025988906024935334, 0.05411205834803614, -0.0637359064029643, -0.09204495719795149, 0.10841518426634389, -0.16433481050614998, 0.2795345632924165},
  },
};

/**
 * Copy numbers into every weight and bias.
 *
 * @param const struct lstm_cell_trainable_params *params
 *   The weights and biases. The struct itself stays as it is, and only the numbers of its layers
 *   are written.
 * @param const double *values
 *   The numbers, in the order of the struct.
 */
static void set_params(const struct lstm_cell_trainable_params *params, const double *values) {
  size_t first = 0;
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list block = lstm_internal_parameters_list(params, index);
    memcpy(block.values, &values[first], block.count * sizeof(double));
    first += block.count;
  }
}

/**
 * Compare the results of a sequence with the second program's.
 *
 * @param struct lstm_cell *cell
 *   The cell with the given weights.
 * @param const struct test_sequence *sequence
 *   The sequence.
 * @param const struct known_case *known
 *   The case.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_results(struct lstm_cell *cell, const struct test_sequence *sequence, const struct known_case *known) {
  char name[NAME_SIZE];
  int forward_status = lstm_cell_forward(cell, sequence->inputs, STEP_COUNT);
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(cell, sequence->outputs);
  if (forward_status != 0 || gradient == NULL) {
    return unit_test_report("the second program", 0, known->name);
  }

  // The output of each step.
  int failures = 0;
  for (int i = 0; i < STEP_COUNT; i++) {
    (void)snprintf(name, sizeof(name), "%s: the output of step %d", known->name, i + 1);
    failures += unit_test_array(name, cell->steps[i]->output->items, &known->outputs[i * OUTPUT_SIZE], OUTPUT_SIZE, TOLERANCE);
  }

  // The gradient by each matrix and each bias.
  size_t first = 0;
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list block = lstm_internal_parameters_list(gradient, index);
    (void)snprintf(name, sizeof(name), "%s: the gradient of block %d", known->name, index);
    failures += unit_test_array(name, block.values, &known->gradient[first], block.count, TOLERANCE);
    first += block.count;
  }

  // The loss. With a learning rate of 0, the training changes nothing.
  struct lstm_cell_training_result *result = lstm_cell_train(cell, sequence->inputs, sequence->outputs, STEP_COUNT);
  if (result == NULL) {
    return failures + unit_test_report("the loss", 0, known->name);
  }
  (void)snprintf(name, sizeof(name), "%s: the loss", known->name);
  failures += unit_test_value(name, result->loss, known->loss, TOLERANCE);
  lstm_cell_training_result_destroy(result);
  return failures;
}

/**
 * Run the cases of the second program.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_cases(void) {
  struct prng *prng = prng_create(1);
  const struct lstm_cell_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = OUTPUT_SIZE, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.0};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  prng_destroy(prng);
  if (cell == NULL) {
    return unit_test_report("the second program", 0, "the cell can be created");
  }
  set_params(cell->params, given_weights);
  int failures = 0;
  size_t case_count = sizeof(known_cases) / sizeof(known_cases[0]);
  for (size_t i = 0; i < case_count; i++) {
    const struct known_case *known = &known_cases[i];
    cell->output_kind = known->kind;
    struct test_sequence *sequence = test_sequence_from_tables(cell, STEP_COUNT, known->first_answer, given_inputs, known->expected);
    if (sequence == NULL) {
      failures += unit_test_report("the second program", 0, "the sequence can be created");
      continue;
    }
    failures += check_known_results(cell, sequence, known);
    test_sequence_destroy(sequence);
  }
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * A cell and its sequence, for the loss whose slopes are measured.
 */
struct slope_place {

  /**
   * The cell. Its learning rate is 0, so that a training changes no weight.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * The sequence.
   *
   * @var const struct test_sequence *sequence.
   */
  const struct test_sequence *sequence;
};

/**
 * Calculate the loss of the sequence.
 *
 * @param void *context
 *   The struct slope_place.
 *
 * @return double
 *   The loss, or NAN when it can't be calculated.
 */
static double calculate_loss(void *context) {
  const struct slope_place *place = context;
  const struct test_sequence *sequence = place->sequence;
  struct lstm_cell_training_result *result = lstm_cell_train(place->cell, sequence->inputs, sequence->outputs, sequence->step_count);
  if (result == NULL) {
    return NAN;
  }
  double loss = result->loss;
  lstm_cell_training_result_destroy(result);
  return loss;
}

/**
 * Compare one block of the gradient with the slopes of the loss.
 *
 * @param struct slope_place *place
 *   The cell and its sequence.
 * @param int index
 *   The number of the block.
 *
 * @return int
 *   How many of its numbers are wrong; -1 when they can't be compared.
 */
static int count_wrong_numbers(struct slope_place *place, int index) {
  struct lstm_number_list weights = lstm_internal_parameters_list(place->cell->params, index);
  double slopes[LARGEST_BLOCK];
  if (weights.count > LARGEST_BLOCK || unit_test_measure_slopes(weights.values, weights.count, DIFFERENCE_STEP, calculate_loss, place, slopes) != 0) {
    return -1;
  }

  // The gradient comes after the slopes, because each training there writes its own one.
  const struct test_sequence *sequence = place->sequence;
  int status = lstm_cell_forward(place->cell, sequence->inputs, sequence->step_count);
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(place->cell, sequence->outputs);
  if (status != 0 || gradient == NULL) {
    return -1;
  }
  const double *computed = lstm_internal_parameters_list(gradient, index).values;
  int wrong_count = 0;
  for (size_t i = 0; i < weights.count; i++) {
    double tolerance = (RELATIVE_TOLERANCE * fabs(slopes[i])) + DIFFERENCE_NOISE;
    if (!unit_test_is_close(computed[i], slopes[i], tolerance)) {
      printf("  block %d, number %zu: %.12g, but the slope is %.12g\n", index, i, computed[i], slopes[i]);
      wrong_count++;
    }
  }
  return wrong_count;
}

/**
 * Compare the gradient by each weight with the slopes of the loss.
 *
 * @param struct lstm_cell *cell
 *   The cell, with a learning rate of 0.
 * @param const struct test_sequence *sequence
 *   The sequence.
 *
 * @return int
 *   How many numbers of the gradient are wrong; -1 when they can't be compared.
 */
static int count_wrong_gradients(struct lstm_cell *cell, const struct test_sequence *sequence) {
  struct slope_place place = {.cell = cell, .sequence = sequence};
  int wrong_count = 0;
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    int count = count_wrong_numbers(&place, index);
    if (count < 0) {
      return -1;
    }
    wrong_count += count;
  }
  return wrong_count;
}

/**
 * One size of the check with finite differences.
 */
struct difference_case {

  /**
   * How many numbers one step gives.
   *
   * @var int output_size.
   */
  int output_size;

  /**
   * How many steps the sequence has.
   *
   * @var int step_count.
   */
  int step_count;

  /**
   * The first step with an expected output.
   *
   * @var int first_answer.
   */
  int first_answer;
};

/**
 * The sizes: one and three outputs, sequences of 1, 2 and 7 steps, and one whose answers come late.
 */
static const struct difference_case difference_cases[] = {
  {1, 1, 0},
  {1, 2, 0},
  {1, 7, 0},
  {3, 1, 0},
  {3, 2, 0},
  {3, 7, 0},
  {3, 7, 5},
};

/**
 * Check one size with one kind of output.
 *
 * @param const struct difference_case *sizes
 *   The size.
 * @param enum lstm_output kind
 *   The kind of output.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_differences(const struct difference_case *sizes, enum lstm_output kind) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "kind %d, %d outputs, %d steps, the first answer at step %d", (int)kind, sizes->output_size, sizes->step_count, sizes->first_answer + 1);
  struct prng *prng = prng_create(7);
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 3, .output_size = sizes->output_size, .output = kind, .learning_rate = 0.0};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  int wrong_count = -1;
  if (cell != NULL) {
    struct test_sequence *sequence = test_sequence_create(cell, sizes->step_count, sizes->first_answer, prng);
    wrong_count = (sequence == NULL) ? -1 : count_wrong_gradients(cell, sequence);
    test_sequence_destroy(sequence);
  }
  lstm_cell_destroy(cell);
  prng_destroy(prng);
  return unit_test_report("the gradient is the finite difference of the loss", wrong_count == 0, name);
}

/**
 * How many numbers of a gradient the cases of the limit set.
 */
#define LIMITED_COUNT 3

/**
 * A gradient whose length is known, and what the limit makes of it.
 */
struct limit_case {

  /**
   * What the case is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The limit.
   *
   * @var double limit.
   */
  double limit;

  /**
   * The numbers before. All others are 0.
   *
   * @var double before[LIMITED_COUNT].
   */
  double before[LIMITED_COUNT];

  /**
   * The numbers after.
   *
   * @var double after[LIMITED_COUNT].
   */
  double after[LIMITED_COUNT];
};

/**
 * The cases. 2, 3 and 6 have the length 7.
 */
static const struct limit_case limit_cases[] = {
  {"a gradient over the limit", 3.5, {2.0, -3.0, 6.0}, {1.0, -1.5, 3.0}},
  {"a gradient a little over the limit", 6.86, {2.0, -3.0, 6.0}, {1.96, -2.94, 5.88}},
  {"a gradient a thousandth over the limit", 6.993, {2.0, -3.0, 6.0}, {1.998, -2.997, 5.994}},
  {"a gradient of the limit's length", 7.0, {2.0, -3.0, 6.0}, {2.0, -3.0, 6.0}},
  {"a gradient below the limit", 7.5, {2.0, -3.0, 6.0}, {2.0, -3.0, 6.0}},
  {"no limit", 0.0, {2.0, -3.0, 6.0}, {2.0, -3.0, 6.0}},
  {"a largest number of 1", 0.5, {0.0, -1.0, 0.0}, {0.0, -0.5, 0.0}},
  {"squares over the range of a double", 3.5, {2e200, -3e200, 6e200}, {1.0, -1.5, 3.0}},
  {"squares under the range of a double", 3.5e-200, {2e-200, -3e-200, 6e-200}, {1e-200, -1.5e-200, 3e-200}},
  {"a gradient of zeros", 1.0, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
};

/**
 * Check the limit of a gradient alone, with its numbers in one block and with the last one in
 * another cell.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_limits(void) {
  struct test_generator generator = {.seed = 8, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.0};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct lstm_cell *other = lstm_cell_create(&options, test_generator_next, &generator);
  if (cell == NULL || other == NULL) {
    lstm_cell_destroy(cell);
    lstm_cell_destroy(other);
    return unit_test_report("the limit", 0, "the cells can be created");
  }
  int failures = 0;
  struct lstm_cell *const cells[] = {cell, other};
  for (size_t i = 0; i < sizeof(limit_cases) / sizeof(limit_cases[0]); i++) {
    const struct limit_case *limited = &limit_cases[i];
    for (size_t cell_count = 1; cell_count <= 2; cell_count++) {
      lstm_internal_parameters_clear(cell->gradients);
      lstm_internal_parameters_clear(other->gradients);
      double *first = cell->gradients->layers[LSTM_FORGET_GATE].weights->items;
      double *last = (cell_count == 1) ? &first[2] : &other->gradients->layers[LSTM_CELL_OUTPUT].bias->items[0];
      first[0] = limited->before[0];
      first[1] = limited->before[1];
      *last = limited->before[2];
      lstm_internal_gradient_limit(cells, cell_count, limited->limit);

      // Relative to the second number, because some cases are very small.
      double size = fabs(limited->after[1]);
      double scale = (size > 0.0) ? size : 1.0;
      const double given[] = {first[0] / scale, first[1] / scale, *last / scale};
      const double expected[] = {limited->after[0] / scale, limited->after[1] / scale, limited->after[2] / scale};
      char name[NAME_SIZE];
      (void)snprintf(name, sizeof(name), "%s, in %s", limited->name, (cell_count == 1) ? "one cell" : "two cells");
      failures += unit_test_array(name, given, expected, LIMITED_COUNT, 1e-15);
    }
  }
  lstm_cell_destroy(cell);
  lstm_cell_destroy(other);
  return failures;
}

/** {@inheritdoc} */
int run_lstm_gradient_unit_tests(void) {
  int failures = check_known_cases();
  failures += check_limits();
  size_t case_count = sizeof(difference_cases) / sizeof(difference_cases[0]);
  for (size_t i = 0; i < case_count; i++) {
    failures += check_differences(&difference_cases[i], LSTM_OUTPUT_NUMBER);
    failures += check_differences(&difference_cases[i], LSTM_OUTPUT_YES_NO);
    failures += check_differences(&difference_cases[i], LSTM_OUTPUT_CLASS);
  }
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
