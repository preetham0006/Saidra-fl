from common.utils import load_data, create_client_data

X_train, X_test, y_train, y_test, label_encoder = load_data()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

clients = create_client_data(
    X_train,
    y_train,
    label_encoder
)

print("\nClient distribution verified.")