from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_rfc(model,y_test, X_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, pos_label="FALLS")
    precision = precision_score(y_test, y_pred, pos_label="FALLS")
    f1 = f1_score(y_test, y_pred, pos_label="FALLS")

    return accuracy, recall, precision, f1