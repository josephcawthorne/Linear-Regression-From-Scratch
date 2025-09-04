# In this file, I am going to try and write a script that automates dot production for a dataset.

# I am going to try and read the dataset from a csv file.

# First of, I am going to read my csv file into this file.

import csv
import json  # added so I can save/load what I have learnt
import os    # added to check if the model file exists

#dataset_file_name = 'dotproductsdata1.csv'
#dataset_file_name = 'dotproductsdata2.csv'
dataset_file_name = 'HousingData.csv'

# I will put the model file name in a variable so it is easy to change if needed later.
MODEL_FILE = 'model_params_02.json'


def save_model(coeffs, headers):
    # I am going to save the coefficients and the feature/target names so I can reuse them later.
    try:
        data = {
            "coefficients": coeffs,
            "feature_headers": headers[:-1] if headers is not None and len(headers) > 1 else [],
            "target_header": headers[-1] if headers is not None and len(headers) > 0 else None
        }
        with open(MODEL_FILE, 'w') as f:
            json.dump(data, f)
    except Exception as e:
        # I will avoid crashing if saving fails.
        print("Warning: could not save model to file. Reason:", str(e))


def load_model():
    # I will try to load previous learning if the file exists.
    if os.path.exists(MODEL_FILE):
        try:
            with open(MODEL_FILE, 'r') as f:
                data = json.load(f)
            coeffs = data.get("coefficients", None)
            feature_headers = data.get("feature_headers", None)
            target_header = data.get("target_header", None)
            return (coeffs, feature_headers, target_header)
        except Exception as e:
            print("Warning: could not load model from file. Reason:", str(e))
            return None
    else:
        return None


def buildGramMatrixAndVector(dataset_file_name):
    # what am I going to do now.
    # I could do with splitting into two more lists, one would be a list of all the values of y. one would be a list of all the x values.

    headers = []
    x_values = []
    y_values = []
    with open(dataset_file_name, 'r') as file:
        reader = csv.reader(file)

        headers = next(reader)

        for row in reader:
            # skip row if any cell is 'NA'
            skip = False
            for cell in row:
                if cell == 'NA':
                    skip = True
                    break

            if skip:
                continue

            # build y values
            y_values.append(float(row[-1]))

            row_x_values_as_numbers = []
            # build x values (all but the last column which is y)
            for x_value in row[0:-1]:
                row_x_values_as_numbers.append(float(x_value))
            x_values.append(row_x_values_as_numbers)

    # I now have the headers, the x values, and the y values.

    # I will first try and get X^T X.
    # I get this by doing getting C0,c1,c2 etc.. and then mutliplying all the c0s together, and then formatting them in a collection.

    # start by getting the c's
    # I could do with flipping the columns into rows for x vals.

    original_x_columns_count = len(x_values[0])

    x_columns_with_values = []  # start with an empty list

    # I don't want to accidentally alias inner lists. I will build an empty list-of-lists by hand.
    empty_list_of_x_rows = []
    num_rows = len(x_values)
    index_for_building = 0
    while index_for_building < num_rows:
        empty_list_of_x_rows.append([])
        index_for_building += 1

    # I will need a deepcopy to duplicate the row-shape safely
    import copy

    i = 0
    while i < original_x_columns_count + 1:
        x_columns_with_values.append(copy.deepcopy(empty_list_of_x_rows))
        i += 1

    # add c0 as the first row in the list (fill all n rows)
    num = 0
    while num < len(x_values):
        x_columns_with_values[0][num] = 1.0
        num += 1

    # fill c1..cp from the original x rows
    num = 0
    while num < original_x_columns_count:
        index = 0
        while index < len(x_values):
            x_columns_with_values[num + 1][index] = float(x_values[index][num])
            index += 1
        num += 1

    # Bascailly, I have got c1 and onwards working now.
    # Next I could do with getting c0 added as the first row for the x_columns_with_values
    # I have done these things above.

    # What should I do now.
    # I kind of need to do cx * cx for all values of x i think.
    # I do c0*c0 c0*c1 ... c1*c1 c1*c2 ... and so on.

    # how do I even automate this.
    # lets say that I have to figure out everything using c0 as the base.

    row_products = []
    y_products = []

    outer_index = 0
    while outer_index < len(x_columns_with_values):
        row = x_columns_with_values[outer_index]

        # X^T X
        single_row_products = []
        nested_index_1 = 0
        while nested_index_1 < len(x_columns_with_values):
            nested_row = x_columns_with_values[nested_index_1]
            row_product_sum = 0.00
            nested_index_2 = 0
            while nested_index_2 < len(nested_row):
                row_product_sum += row[nested_index_2] * nested_row[nested_index_2]
                nested_index_2 += 1
            single_row_products.append(row_product_sum)
            nested_index_1 += 1
        row_products.append(single_row_products)

        # X^T y calculations
        y_single_row_product_sum = 0.00
        nested_index = 0
        while nested_index < len(row):
            y_single_row_product_sum += row[nested_index] * y_values[nested_index]
            nested_index += 1

        y_products.append(y_single_row_product_sum)

        outer_index += 1

    # row_products is X^T X
    # y_products is X^T y
    # We have completed the first part.
    # This is messy code, but it seems to work.

    return (row_products, y_products, headers)


# I am going to add a small helper to get the raw X rows and y values again,
# so I can do gradient descent training (I will keep it separate to avoid breaking things).
def loadRawXY(dataset_file_name):
    headers = []
    x_values = []
    y_values = []
    with open(dataset_file_name, 'r') as file:
        reader = csv.reader(file)
        headers = next(reader)
        for row in reader:
            # skip row if any cell is 'NA'
            skip = False
            c = 0
            while c < len(row):
                if row[c] == 'NA':
                    skip = True
                    break
                c += 1
            if skip:
                continue

            # y
            y_values.append(float(row[-1]))

            # x (no intercept here; I add 1.0 later when I compute)
            row_x = []
            i = 0
            while i < len(row) - 1:
                row_x.append(float(row[i]))
                i += 1
            x_values.append(row_x)
    return x_values, y_values, headers


def solveNormalEquations(xtx, xty):
    # What needs doing now?
    # I need to solve XtX * b = XtY. I am going to do Gauss-Jordan with a bit of pivoting.
    # I will build an augmented matrix [XtX | XtY] and then reduce it.

    # build augmented
    aug = []
    i = 0
    size = len(xtx)
    while i < size:
        row = []
        j = 0
        while j < size:
            row.append(float(xtx[i][j]))
            j += 1
        row.append(float(xty[i]))
        aug.append(row)
        i += 1

    # Gauss-Jordan elimination with simple partial pivoting
    col = 0
    while col < size:
        # find pivot row
        pivot_row = col
        pivot_value = abs(aug[pivot_row][col])
        r = col + 1
        while r < size:
            if abs(aug[r][col]) > pivot_value:
                pivot_value = abs(aug[r][col])
                pivot_row = r
            r += 1

        # swap if needed
        if pivot_row != col:
            temp = aug[col]
            aug[col] = aug[pivot_row]
            aug[pivot_row] = temp

        # normalize pivot row
        pivot = aug[col][col]
        if pivot == 0.0:
            # I will just leave it as is (singular). Returning zeros is safer than crashing.
            # But I will still try to move on to avoid stopping the script.
            pass
        else:
            j = col
            while j < size + 1:
                aug[col][j] = aug[col][j] / pivot
                j += 1

        # eliminate other rows
        r = 0
        while r < size:
            if r != col:
                factor = aug[r][col]
                j = col
                while j < size + 1:
                    aug[r][j] = aug[r][j] - factor * aug[col][j]
                    j += 1
            r += 1

        col += 1

    # extract solution
    b = []
    i = 0
    while i < size:
        b.append(aug[i][size])
        i += 1

    return b


def predict_with_coeffs(coeffs, feature_values):
    # The format I am using is: y_hat = b0*1 + b1*x1 + b2*x2 + ...
    # feature_values does not include the intercept (I will add 1.0 myself)
    total = 0.0
    # add intercept
    if len(coeffs) > 0:
        total += coeffs[0] * 1.0

    i = 1
    j = 0
    while i < len(coeffs) and j < len(feature_values):
        total += coeffs[i] * float(feature_values[j])
        i += 1
        j += 1

    return total


# I will add a simple gradient descent training that uses MSE and batch updates.
def train_with_gradient_descent(x_rows, y_vals, start_coeffs, epochs=750, lr=0.0000007, log_every=75):
    # x_rows is a list of lists (features only, no intercept column)
    # start_coeffs is [b0, b1, ...]
    if start_coeffs is None or len(start_coeffs) == 0:
        # init coeffs to zeros (intercept + feature count)
        feature_count = 0
        if len(x_rows) > 0:
            feature_count = len(x_rows[0])
        start_coeffs = [0.0] * (feature_count + 1)

    coeffs = [float(v) for v in start_coeffs]  # copy
    n = len(x_rows)

    # I will compute loss for simple logging
    def mse():
        total = 0.0
        r = 0
        while r < n:
            # y_hat = b0 + sum(bj*xj)
            yh = coeffs[0]
            c = 0
            while c < len(x_rows[r]):
                yh += coeffs[c + 1] * x_rows[r][c]
                c += 1
            err = yh - y_vals[r]
            total += err * err
            r += 1
        return total / n if n > 0 else 0.0

    e = 1
    while e <= epochs:
        # gradients
        g0 = 0.0  # for intercept
        # build a gradient list for features
        gj = [0.0] * (len(coeffs) - 1)

        r = 0
        while r < n:
            # prediction
            y_hat = coeffs[0]
            c = 0
            while c < len(x_rows[r]):
                y_hat += coeffs[c + 1] * x_rows[r][c]
                c += 1

            error = (y_hat - y_vals[r])

            # accumulate grads
            g0 += 2.0 * error
            c = 0
            while c < len(gj):
                gj[c] += 2.0 * error * x_rows[r][c]
                c += 1

            r += 1

        # average them
        g0 = g0 / n if n > 0 else 0.0
        c = 0
        while c < len(gj):
            gj[c] = gj[c] / n if n > 0 else 0.0
            c += 1

        # update coeffs
        coeffs[0] = coeffs[0] - lr * g0
        c = 0
        while c < len(gj):
            coeffs[c + 1] = coeffs[c + 1] - lr * gj[c]
            c += 1

        if log_every and (e % log_every == 0 or e == 1 or e == epochs):
            print("[epoch " + str(e) + "] loss=" + str(mse()))

        e += 1

    return coeffs


# ---- MAIN FLOW ----

# I will first try to load any previously saved learning so I can reuse it for predictions if I want to.
loaded = load_model()
loaded_coeffs = None
loaded_feature_headers = None
loaded_target_header = None
if loaded is not None:
    loaded_coeffs = loaded[0]
    loaded_feature_headers = loaded[1]
    loaded_target_header = loaded[2]
    if loaded_coeffs is not None:
        print("Loaded existing model parameters from", MODEL_FILE)

gramMatrixAndVectorAndHeaders = buildGramMatrixAndVector(dataset_file_name)

xtx = gramMatrixAndVectorAndHeaders[0]
xty = gramMatrixAndVectorAndHeaders[1]
headers = gramMatrixAndVectorAndHeaders[2]

print("X^T X:")
row_i = 0
while row_i < len(xtx):
    print(xtx[row_i])
    row_i += 1

print("X^T y:")
item_i = 0
while item_i < len(xty):
    print(xty[item_i])
    item_i += 1

# I will also load the raw rows (features) and targets so I can run gradient descent.
raw_x, raw_y, _ = loadRawXY(dataset_file_name)

# I will now train using gradient descent (so it keeps improving each time I run it).
# prefer continuing from any loaded coefficients if present
coefficients = train_with_gradient_descent(
    raw_x,
    raw_y,
    start_coeffs=loaded_coeffs,
    epochs=750,         # I am keeping this similar to earlier choices
    lr=0.0000007,       # a small step to keep things stable with house-size scales
    log_every=75
)

print("Learned coefficients (b0, b1, ...):")
print(coefficients)

# I will save what I have learnt so I can reuse it next time without starting from scratch.
save_model(coefficients, headers)

# I will also add a quick interactive prediction so I can try it on the command line if I want to.
# The order of features will follow the CSV column order, excluding the last column which is y.
# I will print the names (from headers) to make it obvious.
if headers is not None and len(headers) > 1:
    # headers example: ["size","bedrooms","bathrooms","price"]
    # features_to_prompt: all but the last header
    print("If you want to try a prediction now, enter values for the features (not including the target).")
    print("The features are (in this order):")

    # prefer persisted headers if available (so prediction uses existing learning)
    feature_names_for_prompt = loaded_feature_headers if loaded_feature_headers is not None and len(loaded_feature_headers) > 0 else headers[:-1]
    target_name_for_prompt = loaded_target_header if loaded_target_header is not None else headers[-1]

    # print feature names (exclude the last column which is y)
    h_i = 0
    while h_i < len(feature_names_for_prompt):
        print(" - " + str(feature_names_for_prompt[h_i]))
        h_i += 1

    try:
        want_predict = input("Type 'predict' to enter values now, or just press Enter to skip: ")
    except EOFError:
        want_predict = ""

    if want_predict == "predict":
        feature_inputs = []
        f_i = 0
        while f_i < len(feature_names_for_prompt):
            # read a single float for each feature
            prompt_text = "Enter a value for " + str(feature_names_for_prompt[f_i]) + ": "
            user_text = input(prompt_text)
            # I will convert to float and append
            feature_inputs.append(float(user_text))
            f_i += 1

        # prefer using latest coefficients (these now include any loaded params + new training)
        coeffs_for_prediction = coefficients
        y_hat_value = predict_with_coeffs(coeffs_for_prediction, feature_inputs)
        print("Predicted " + str(target_name_for_prompt) + " = " + str(y_hat_value))
