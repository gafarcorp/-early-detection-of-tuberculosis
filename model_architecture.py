import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D, GlobalMaxPooling2D,
    Dense, Dropout, BatchNormalization, Activation, Input, concatenate,
    SeparableConv2D, Add, AveragePooling2D
)
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from tensorflow.keras.regularizers import l2
from tensorflow.keras.applications import (
    VGG16, VGG19, ResNet50, InceptionV3, DenseNet121, MobileNetV2, EfficientNetB0
)

class TBDetectionModel:
    def __init__(self, input_shape=(224, 224, 1), num_classes=1):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_custom_cnn(self):
        """Build custom CNN architecture optimized for TB detection"""
        
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), padding='same', input_shape=self.input_shape),
            BatchNormalization(),
            Activation('relu'),
            Conv2D(32, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            Conv2D(64, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            Conv2D(128, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            # Fourth Convolutional Block
            Conv2D(256, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            Conv2D(256, (3, 3), padding='same'),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            # Global Average Pooling
            GlobalAveragePooling2D(),
            
            # Dense Layers
            Dense(512, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Activation('relu'),
            Dropout(0.5),
            
            Dense(256, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            Activation('relu'),
            Dropout(0.5),
            
            # Output Layer
            Dense(self.num_classes, activation='sigmoid')
        ])
        
        self.model = model
        return model
    
    def build_densenet_based(self):
        """Build DenseNet-based model for TB detection"""
        
        # Use pre-trained DenseNet121
        base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Build the model
        inputs = Input(shape=self.input_shape)
        
        # Convert grayscale to RGB for pre-trained model
        x = tf.keras.layers.Conv2D(3, (1, 1), padding='same')(inputs)
        x = base_model(x, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        outputs = Dense(self.num_classes, activation='sigmoid')(x)
        
        model = Model(inputs, outputs)
        self.model = model
        return model
    
    def build_efficientnet_based(self):
        """Build EfficientNet-based model for TB detection"""
        
        # Use pre-trained EfficientNetB0
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Build the model
        inputs = Input(shape=self.input_shape)
        
        # Convert grayscale to RGB for pre-trained model
        x = tf.keras.layers.Conv2D(3, (1, 1), padding='same')(inputs)
        x = base_model(x, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        outputs = Dense(self.num_classes, activation='sigmoid')(x)
        
        model = Model(inputs, outputs)
        self.model = model
        return model
    
    def build_residual_cnn(self):
        """Build Residual CNN architecture"""
        
        def residual_block(x, filters, kernel_size=3, stride=1):
            """Residual block with batch normalization"""
            shortcut = x
            
            # First conv layer
            x = Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
            
            # Second conv layer
            x = Conv2D(filters, kernel_size, strides=1, padding='same')(x)
            x = BatchNormalization()(x)
            
            # Shortcut connection
            if stride != 1 or shortcut.shape[-1] != filters:
                shortcut = Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
                shortcut = BatchNormalization()(shortcut)
            
            x = Add()([x, shortcut])
            x = Activation('relu')(x)
            
            return x
        
        inputs = Input(shape=self.input_shape)
        
        # Initial conv layer
        x = Conv2D(64, (7, 7), strides=2, padding='same')(inputs)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = MaxPooling2D((3, 3), strides=2, padding='same')(x)
        
        # Residual blocks
        x = residual_block(x, 64, stride=1)
        x = residual_block(x, 64, stride=1)
        x = residual_block(x, 64, stride=1)
        
        x = residual_block(x, 128, stride=2)
        x = residual_block(x, 128, stride=1)
        x = residual_block(x, 128, stride=1)
        x = residual_block(x, 128, stride=1)
        
        x = residual_block(x, 256, stride=2)
        x = residual_block(x, 256, stride=1)
        x = residual_block(x, 256, stride=1)
        x = residual_block(x, 256, stride=1)
        x = residual_block(x, 256, stride=1)
        x = residual_block(x, 256, stride=1)
        
        x = residual_block(x, 512, stride=2)
        x = residual_block(x, 512, stride=1)
        x = residual_block(x, 512, stride=1)
        
        # Global average pooling
        x = GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        
        outputs = Dense(self.num_classes, activation='sigmoid')(x)
        
        model = Model(inputs, outputs)
        self.model = model
        return model
    
    def compile_model(self, learning_rate=0.001, optimizer='adam'):
        """Compile the model with appropriate loss function and metrics"""
        
        if optimizer == 'adam':
            opt = Adam(learning_rate=learning_rate)
        elif optimizer == 'rmsprop':
            opt = RMSprop(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = SGD(learning_rate=learning_rate, momentum=0.9)
        else:
            opt = Adam(learning_rate=learning_rate)
        
        # For binary classification
        if self.num_classes == 1:
            loss = 'binary_crossentropy'
            metrics = ['accuracy', 
                      tf.keras.metrics.Precision(name='precision'),
                      tf.keras.metrics.Recall(name='recall'),
                      tf.keras.metrics.AUC(name='auc')]
        else:
            loss = 'categorical_crossentropy'
            metrics = ['accuracy']
        
        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )
        
        return self.model
    
    def get_model_summary(self):
        """Get model architecture summary"""
        if self.model is not None:
            return self.model.summary()
        else:
            print("Model not built yet. Please build a model first.")
            return None
    
    def unfreeze_layers(self, num_layers=None):
        """Unfreeze layers for fine-tuning (for pre-trained models)"""
        if self.model is not None:
            if num_layers is None:
                # Unfreeze all layers
                for layer in self.model.layers:
                    layer.trainable = True
            else:
                # Unfreeze last num_layers layers
                for layer in self.model.layers[-num_layers:]:
                    layer.trainable = True
            print(f"Unfroze {num_layers if num_layers else 'all'} layers for fine-tuning.")
        else:
            print("Model not built yet. Please build a model first.")

class ModelEnsemble:
    def __init__(self, models):
        """Initialize ensemble of models"""
        self.models = models
    
    def predict_ensemble(self, X):
        """Make ensemble predictions"""
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        return ensemble_pred
    
    def predict_class_ensemble(self, X, threshold=0.5):
        """Make binary class predictions using ensemble"""
        ensemble_pred = self.predict_ensemble(X)
        return (ensemble_pred > threshold).astype(int)

if __name__ == "__main__":
    # Example usage
    print("Building TB Detection Models...")
    
    # Build custom CNN
    custom_model = TBDetectionModel(input_shape=(224, 224, 1))
    custom_cnn = custom_model.build_custom_cnn()
    custom_model.compile_model(learning_rate=0.001)
    
    print("\nCustom CNN Model Summary:")
    custom_model.get_model_summary()
    
    # Build DenseNet-based model
    densenet_model = TBDetectionModel(input_shape=(224, 224, 1))
    densenet_cnn = densenet_model.build_densenet_based()
    densenet_model.compile_model(learning_rate=0.0001)
    
    print("\nDenseNet-based Model Summary:")
    densenet_model.get_model_summary()
    
    # Build EfficientNet-based model
    efficientnet_model = TBDetectionModel(input_shape=(224, 224, 1))
    efficientnet_cnn = efficientnet_model.build_efficientnet_based()
    efficientnet_model.compile_model(learning_rate=0.0001)
    
    print("\nEfficientNet-based Model Summary:")
    efficientnet_model.get_model_summary()
    
    print("\nAll models built successfully!")