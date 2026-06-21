from datetime import datetime
from math import sqrt

import numpy as np
from numpy import split
from numpy import array
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_pinball_loss, \
    mean_squared_log_error, median_absolute_error, explained_variance_score, r2_score
from sklearn.metrics import  mean_absolute_percentage_error as skmape
from sklearn.model_selection import train_test_split
from matplotlib import pyplot



# split a univariate dataset into train/test sets
from sklearn.preprocessing import MinMaxScaler


def weighted_mape_np(y_true, y_pred):
    """
    Weighted MAPE w czystym NumPy:
    sum(|y_true - y_pred|) / clip(sum(y_true), 1, 1000) * 100
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    tot = np.sum(y_true)
    tot = np.clip(tot, 1.0, 1000.0)
    wmape = np.sum(np.abs(y_true - y_pred)) / tot * 100.0
    return wmape


def split_dataset(data):
    # split
    train_ratio = 0.7
    validation_ratio = 0.2
    test_ratio = 0.10


    train, test = train_test_split(data, test_size=1 - train_ratio, shuffle=False)

    val, test = train_test_split(test, test_size=test_ratio / (test_ratio + validation_ratio), shuffle=False)

    print(len(test))
    print(len(train))
    print(len(val))
    test = np.nan_to_num(test) # mean
    train = np.nan_to_num(train) # mean
    val = np.nan_to_num(val)
    return train, test, val


def mean_absolute_percentage_error(real, pred):
    '''Add mask'''
    mask = (real > 1.)
    return skmape(real[mask], pred[mask])

# evaluate one or more weekly forecasts against expected values
def evaluate_forecasts(actual, predicted):
    scores = list()
    actual = abs(actual)
    predicted = abs(predicted)
    # if predicted >= 20:
    #     predicted = 10
    # calculate an RMSE score for each day
    # for i in range(actual.shape[1]):
    maxi = max(actual[:, 0])
        # calculate mse
    mae = mean_absolute_error(actual[:,0], predicted[:,0])
    print('MAE:', mae)
    mae = mean_absolute_error(actual[:, 0], predicted[:, 0]) / maxi
    print('NMAE:', mae)
    mpl = mean_pinball_loss(actual[:,0], predicted[:,0])
    print('MPL:', mpl)
    mape = mean_absolute_percentage_error(actual[:,0], predicted[:,0])
    print('MAPE:', mape)
    wmape = weighted_mape_np(actual[:, 0], predicted[:, 0])
    print('WMAPE:', float(wmape))
    # msle = mean_squared_log_error(actual[:, i], predicted[:, i])
    # print('MSLE:', msle)
    mse = mean_squared_error(actual[:,0], predicted[:,0])
    print('MSE:', mse)
    meae = median_absolute_error(actual[:,0], predicted[:,0])
    print('MEAE:', meae)
    evs = explained_variance_score(actual[:,0], predicted[:,0])
    print('EVS:', evs)
    r2 = r2_score(predicted[:,0], actual[:,0])
    print('R2:', r2)
    # calculate rmse
    rmse = sqrt(mse)
    # store
    print('RMSE: ', rmse)
    scores.append(rmse)
    scores.append(mae)
    scores.append(mpl)
    scores.append(mape)
    #scores.append(msle)
    scores.append(mse)
    scores.append(meae)
    scores.append(evs)
    scores.append(r2)
    print('REAL:', np.mean(actual), 'PREDICTED:', np.mean(predicted))
    np.random.seed(19680801)

    dt = 0.01
    t = np.arange(0, 2005, dt)

    fig, axs = pyplot.subplots(2, 1)
    axs[0].plot(actual[:,0])
    axs[0].set_xlabel('item')
    axs[0].set_ylabel('actual')
    axs[0].grid(True)

    axs[1].plot(predicted[:,0])
    axs[1].set_xlabel('item')
    axs[1].set_ylabel('predicted')
    axs[1].grid(True)

    now = datetime.now()
    date_time = now.strftime("%d%m%Y%H%M%S")
    fig.tight_layout()
    pyplot.savefig('MultiLSTM'+date_time+'.png')

    predict_plot = predicted[:, 0]
    true_plot = actual[:, 0]

    pyplot.figure(figsize=(16, 6))
    pyplot.plot(true_plot, label='True', linewidth=1)
    pyplot.plot(predict_plot, label=' MultiLSTM', color='y', linewidth=1)

    pyplot.ylabel('Predykcja energii')
    pyplot.xlabel('Próbka testowa')
    pyplot.legend()
    now = datetime.now()
    date_time = now.strftime("%d%m%Y%H%M%S")
    pyplot.savefig('MultiLSTM' + date_time + '.png')
    print(predicted[:,0])

    # # calculate overall RMSE
#     s = 0
#     for row in range(actual.shape[0]):
#         for col in range(actual.shape[1]):
#             s += (actual[row, col] - predicted[row, col])**2
#     score = sqrt(s / (actual.shape[0] * actual.shape[1]))
#     return score, scores
#
# # summarize scores
# def summarize_scores(name, score, scores):
#     s_scores = ', '.join(['%.1f' % s for s in scores])
#     print('%s: [%.3f] %s' % (name, score, s_scores))



def evaluate_forecasts_dict(actual, predicted):
    """Zwraca metryki jako dict (bez wykresów)."""

    actual = np.abs(actual)
    predicted = np.abs(predicted)

    maxi = max(actual[:, 0])

    mae = mean_absolute_error(actual[:, 0], predicted[:, 0])
    nmae = mae / maxi
    mpl = mean_pinball_loss(actual[:, 0], predicted[:, 0])
    mape_val = mean_absolute_percentage_error(actual[:, 0], predicted[:, 0])
    mse = mean_squared_error(actual[:, 0], predicted[:, 0])
    rmse = sqrt(mse)
    meae = median_absolute_error(actual[:, 0], predicted[:, 0])
    evs = explained_variance_score(actual[:, 0], predicted[:, 0])
    r2 = r2_score(actual[:, 0], predicted[:, 0])

    return {
        "RMSE": rmse,
        "MAE": mae,
        "NMAE": nmae,
        "MPL": mpl,
        "MAPE": mape_val,
        "MSE": mse,
        "MEAE": meae,
        "EVS": evs,
        "R2": r2,
    }

