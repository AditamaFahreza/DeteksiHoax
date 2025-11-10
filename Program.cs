using System;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace DeteksiHoaxKonoha
{
    public class ModelInput
    {
        [LoadColumn(0)]
        public string? label { get; set; }

        [LoadColumn(2)]
        public string? body { get; set; }
    }

    public class ModelOutput
    {
        [ColumnName("PredictedLabel")]
        public string? PredictedLabel { get; set; }
        public float[]? Score { get; set; }
    }


    class Program
    {
        private static string DATASET_FILE_PATH = "Scrapping.csv";

        static void Main(string[] args)
        {
            // 1. Inisialisasi MLContext
            var mlContext = new MLContext();

            // 2. Muat data dari file CSV
            Console.WriteLine("Memuat data...");
            IDataView dataView = mlContext.Data.LoadFromTextFile<ModelInput>(
                                            path: DATASET_FILE_PATH,
                                            hasHeader: false,
                                            separatorChar: ';',
                                            allowQuoting: true);
            dataView = mlContext.Data.SkipRows(dataView, 1);
            // 3. Bagi data menjadi data Latih (80%) dan data Uji (20%)
            DataOperationsCatalog.TrainTestData dataSplit = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
            IDataView trainData = dataSplit.TrainSet;
            IDataView testData = dataSplit.TestSet;


            // 4. Bangun Pipeline Transformasi dan Pelatihan
            Console.WriteLine("Membangun pipeline...");
            var pipeline =
                // 4.1 Ubah label Teks menjadi Angka 
                mlContext.Transforms.Conversion.MapValueToKey(inputColumnName: "label", outputColumnName: "label")

                // 4.2 Ubah TeksBerita menjadi vektor angka
                .Append(mlContext.Transforms.Text.FeaturizeText(inputColumnName: "body", outputColumnName: "Features"))

                // 4.3 Tambahkan algoritma pelatihan (Trainer)
                // Kita pakai "SdcaMaximumEntropy" yang bagus untuk klasifikasi teks multi-kelas
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy("label", "Features"))

                // 4.4 Ubah hasil prediksi (angka) kembali menjadi Teks (label asli)
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            // 5. Latih Model
            Console.WriteLine("Melatih model...");
            var model = pipeline.Fit(trainData);
            Console.WriteLine("Model selesai dilatih.");

            // 6. Evaluasi Model dengan data Uji
            Console.WriteLine("Mengevaluasi akurasi model...");
            var predictions = model.Transform(testData);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, "label");

            // 7. Tampilkan Hasil Akurasi 
            Console.WriteLine("-------------------------------------------------");
            Console.WriteLine($"*** HASIL EVALUASI MODEL ***");
            Console.WriteLine($"Akurasi (Micro): {metrics.MicroAccuracy:P2}"); // Akurasi keseluruhan
            Console.WriteLine($"Akurasi (Macro): {metrics.MacroAccuracy:P2}"); // Rata-rata akurasi per kelas
            Console.WriteLine($"Log-Loss: {metrics.LogLoss:F2}");
            Console.WriteLine("-------------------------------------------------");


            // 9. Uji Coba Prediksi
            Console.WriteLine("\n--- Uji Coba Prediksi ---");
            TestPrediction(mlContext, model, "Ditemukan ular berkepala 5 di Desa Konoha");
        }

        // Fungsi helper untuk melakukan satu kali prediksi
        private static void TestPrediction(MLContext mlContext, ITransformer model, string textToPredict)
        {
            var predictionEngine = mlContext.Model.CreatePredictionEngine<ModelInput, ModelOutput>(model);

            // data input
            var input = new ModelInput
            {
                body = textToPredict
            };

            // Dapatkan prediksi
            var prediction = predictionEngine.Predict(input);

            // Tampilkan hasil
            Console.WriteLine($"Teks: \"{textToPredict}\"");
            Console.WriteLine($"Prediksi: {prediction.PredictedLabel}");
            Console.WriteLine("-------------------------");
        }
    }
}