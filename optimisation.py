import numpy as np


class GradientDescent:
    """
    Classe d'optimisation par descente de gradient basée sur descente_stochastique.py :
    - Descente classique (batch_size = N)
    - Descente par mini-lots (1 < batch_size < N)
    - Descente stochastique (batch_size = 1)
    - Option d'accélération par méthode du moment (Chapitre 1, Déf. 2.3)
    """

    def __init__(
        self,
        gradient,
        learning_rate=0.01,
        max_iterations=1000,
        epsilon=1e-6,
        batch_size=1,
        momentum=0.0,
        loss_fn=None,
    ):
        self.gradient = gradient
        self.learning_rate = learning_rate
        self.initial_learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.momentum = momentum
        self.loss_fn = loss_fn

        self.num_iterations = 0
        self.loss_history = []

    def descent(self, initial_point, data=None, val_data=None):
        current_point = initial_point.copy()
        previous_step = np.zeros_like(current_point)
        stopped = False
        self.loss_history = []

        for epoch in range(self.max_iterations):
            if data is not None:
                # Mélange des données au début de chaque époque (Chapitre 1, Déf. 2.2)
                np.random.shuffle(data)

                for i in range(0, len(data), self.batch_size):
                    mini_batch = data[i : min(i + self.batch_size, len(data))]
                    current_gradient = self.gradient(current_point, mini_batch)

                    if np.linalg.norm(current_gradient) < self.epsilon:
                        stopped = True
                        break

                    new_point = self.update(current_point, current_gradient, previous_step)
                    previous_step = new_point - current_point
                    current_point = new_point
            else:
                current_gradient = self.gradient(current_point)

                if np.linalg.norm(current_gradient) < self.epsilon:
                    stopped = True
                    break

                new_point = self.update(current_point, current_gradient, previous_step)
                previous_step = new_point - current_point
                current_point = new_point

            # Enregistrement de l'erreur à la fin de l'époque pour l'analyse
            if self.loss_fn is not None:
                train_loss = self.loss_fn(current_point, data)
                if val_data is not None:
                    test_loss = self.loss_fn(current_point, val_data)
                    self.loss_history.append((train_loss, test_loss))
                else:
                    self.loss_history.append(train_loss)

            if stopped:
                break

        self.num_iterations = epoch + 1 if not stopped else epoch
        return current_point

    def update(self, point, gradient_value, previous_step=0.0):
        # Récurrence avec moment (Chapitre 1, Déf. 2.3 : mu = 0 => descente standard)
        return point + self.momentum * previous_step - self.learning_rate * gradient_value