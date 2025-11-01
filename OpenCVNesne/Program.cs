using OpenCvSharp;
using OpenCvSharp.Dnn;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

class Program
{
    // COCO-80 sınıf isimleri (ekranda isim göstermek için)
    static readonly string[] Labels = new[]
    {
        "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
        "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse",
        "sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie",
        "suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove",
        "skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon",
        "bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut",
        "cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
        "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book",
        "clock","vase","scissors","teddy bear","hair drier","toothbrush"
    };

    struct Detection { public Rect Rect; public float Score; public int ClassId; }

    static void Main(string[] args)
    {
        // === Model yolu ===
        string modelPath = Path.Combine(AppContext.BaseDirectory, "Assets", "object_detection_yolox_2022nov.onnx");
        if (!File.Exists(modelPath))
        {
            Console.WriteLine("Model bulunamadı: " + modelPath);
            return;
        }

        // === Parametreler ===
        float confThresholdDetect = 0.60f; // dedeksiyon karelerinde daha yüksek eşik
        float confThresholdDraw = 0.50f; // NMS ve çizimde alt eşik
        float nmsThreshold = 0.50f;
        Size inputSize = new Size(640, 640);
        const int DETECT_EVERY = 2;     // her 2 karede bir dedeksiyon

        // === Ağ ===
        var net = CvDnn.ReadNet(modelPath);
        net.SetPreferableBackend(Backend.OPENCV);
        net.SetPreferableTarget(Target.CPU);

        // === Kaynak: arg[0] varsa video, yoksa kamera ===
        using var cap = (args.Length > 0 && File.Exists(args[0])) ? new VideoCapture(args[0]) : new VideoCapture(0);
        if (!cap.IsOpened())
        {
            Console.WriteLine("Video/kamera açılamadı.");
            return;
        }

        // OpenCV optimizasyonları + kamera çözünürlüğü
        Cv2.SetUseOptimized(true);
        Cv2.SetNumThreads(Environment.ProcessorCount);
        cap.Set(VideoCaptureProperties.FrameWidth, 640);
        cap.Set(VideoCaptureProperties.FrameHeight, 480);
        // cap.Set(VideoCaptureProperties.Fps, 30); // destekliyorsa

        using var win = new Window("YOLOX (OpenCV DNN) – optimized");
        using var frame = new Mat();

        int[] strides = { 8, 16, 32 };
        var (grids, expandedStrides) = BuildGridsSafe(inputSize, strides); // tuple

        // frame skipping için state
        int frameIdx = 0;
        List<Detection> lastDets = new List<Detection>();
        double lastScale = 1.0;

        while (true)
        {
            if (!cap.Read(frame) || frame.Empty()) break;

            // Her N. karede bir dedeksiyon
            if (frameIdx % DETECT_EVERY == 0)
            {
                // 1) Letterbox (üst-sol hizalı, pad=114)
                var lb = LetterboxTopLeft(frame, inputSize, new Scalar(114, 114, 114));
                Mat letterboxed = lb.Image;
                double scale = lb.Scale;

                // 2) Blob (BGR->RGB, 1.0)
                Mat blob = CvDnn.BlobFromImage(letterboxed, 1.0, inputSize, new Scalar(), swapRB: true, crop: false);
                net.SetInput(blob);

                // 3) Forward
                Mat output = net.Forward(); // [1, N, 85]

                // 4) Post-process (daha yüksek conf ile daha az kutu → daha hızlı NMS)
                List<Detection> dets = PostprocessYoloX(output, grids, expandedStrides, confThresholdDetect, nmsThreshold);

                // state güncelle
                lastDets = dets;
                lastScale = scale;

                // temizlik
                output.Dispose();
                blob.Dispose();
                letterboxed.Dispose();
            }

            // Çizim (en son bulunan kutular)
            foreach (var d in lastDets)
            {
                if (d.Score < confThresholdDraw) continue;

                Rect b = d.Rect;
                Rect scaled = new Rect(
                    (int)System.Math.Round(b.X / lastScale),
                    (int)System.Math.Round(b.Y / lastScale),
                    (int)System.Math.Round(b.Width / lastScale),
                    (int)System.Math.Round(b.Height / lastScale)
                );

                string label = (d.ClassId >= 0 && d.ClassId < Labels.Length) ? Labels[d.ClassId] : $"id:{d.ClassId}";
                Cv2.Rectangle(frame, scaled, Scalar.LimeGreen, 2);
                Cv2.PutText(frame, $"{label} {d.Score * 100:0.1}%",
                    new Point(scaled.X, System.Math.Max(scaled.Y - 5, 15)),
                    HersheyFonts.HersheySimplex, 0.6, Scalar.Yellow, 2);
            }

            Cv2.PutText(frame, $"YOLOX  detect_every={DETECT_EVERY}  conf>={confThresholdDetect}  nms={nmsThreshold}",
                new Point(10, 30), HersheyFonts.HersheySimplex, 0.7, Scalar.Red, 2);

            win.ShowImage(frame);

            int key = Cv2.WaitKey(1);
            if (key == 27 || key == 'q') break;

            frameIdx++;
        }

        grids.Dispose();
        expandedStrides.Dispose();
    }

    // -------- YOLOX Postprocess --------
    static List<Detection> PostprocessYoloX(Mat output, Mat grids, Mat expandedStrides,
                                            float confThreshold, float nmsThreshold)
    {
        // Çıkış: [1, N, 85]  (N=8400)
        int nPred = output.Size(1);
        int nAttr = output.Size(2); // 85 = 4 (xywh) + 1 (obj) + 80 (class)

        // [1,N,85] -> [N,85]
        Mat dets = output.Reshape(1, nPred);

        // xy = dets[0:2] + grid
        Mat xy = new Mat();
        Cv2.Add(dets.ColRange(0, 2), grids, xy);

        // wh = exp(dets[2:4])
        Mat whExp = new Mat();
        Cv2.Exp(dets.ColRange(2, 4), whExp);

        // Kutular
        Rect2f[] boxes = new Rect2f[nPred];
        for (int r = 0; r < nPred; r++)
        {
            float stride = expandedStrides.At<float>(r, 0);

            float cx = xy.At<float>(r, 0) * stride;
            float cy = xy.At<float>(r, 1) * stride;
            float w = whExp.At<float>(r, 0) * stride;
            float h = whExp.At<float>(r, 1) * stride;

            float x1 = cx - w / 2f;
            float y1 = cy - h / 2f;
            boxes[r] = new Rect2f(x1, y1, w, h);
        }

        // Skor ve sınıf seçimi
        var prelim = new List<Detection>(256);
        for (int r = 0; r < nPred; r++)
        {
            float obj = dets.At<float>(r, 4);
            if (obj <= 0) continue;

            int bestCls = -1;
            float bestScore = 0f;
            for (int c = 0; c < 80; c++)
            {
                float sc = dets.At<float>(r, 5 + c) * obj;
                if (sc > bestScore)
                {
                    bestScore = sc;
                    bestCls = c;
                }
            }
            if (bestScore < confThreshold) continue;

            Rect2f b = boxes[r];
            if (b.Width <= 0 || b.Height <= 0) continue;

            prelim.Add(new Detection
            {
                Rect = new Rect((int)b.X, (int)b.Y, (int)b.Width, (int)b.Height),
                Score = bestScore,
                ClassId = bestCls
            });
        }

        // Per-class NMS
        var final = new List<Detection>();
        foreach (var g in prelim.GroupBy(d => d.ClassId))
        {
            List<Rect> bxs = g.Select(d => d.Rect).ToList();
            List<float> scs = g.Select(d => d.Score).ToList();

            int[] keep;
            CvDnn.NMSBoxes(bxs, scs, confThreshold, nmsThreshold, out keep, 1.0f, 0);
            foreach (int idx in keep)
                final.Add(g.ElementAt(idx));
        }

        xy.Dispose();
        whExp.Dispose();
        dets.Dispose();

        return final;
    }

    // -------- Grid & Stride (tuple döner) --------
    static (Mat Grids, Mat ExpandedStrides) BuildGridsSafe(Size inputSize, int[] strides)
    {
        int total = 0;
        var dims = new List<(int wCells, int hCells, int stride)>();
        foreach (int s in strides)
        {
            int w = inputSize.Width / s;
            int h = inputSize.Height / s;
            dims.Add((w, h, s));
            total += w * h;
        }

        Mat grids = new Mat(total, 2, MatType.CV_32FC1);
        Mat expandedStrides = new Mat(total, 1, MatType.CV_32FC1);

        int row = 0;
        foreach (var tup in dims)
        {
            int wCells = tup.wCells, hCells = tup.hCells, s = tup.stride;
            for (int y = 0; y < hCells; y++)
            {
                for (int x = 0; x < wCells; x++)
                {
                    grids.Set(row, 0, (float)x);
                    grids.Set(row, 1, (float)y);
                    expandedStrides.Set(row, 0, (float)s);
                    row++;
                }
            }
        }
        return (grids, expandedStrides);
    }

    // -------- Letterbox (üst-sol hizalı, pad=114) – tuple döner --------
    static (Mat Image, double Scale) LetterboxTopLeft(Mat src, Size dst, Scalar padColor)
    {
        double scale = System.Math.Min((double)dst.Width / src.Cols, (double)dst.Height / src.Rows);
        int nw = (int)System.Math.Round(src.Cols * scale);
        int nh = (int)System.Math.Round(src.Rows * scale);

        Mat resized = new Mat();
        Cv2.Resize(src, resized, new Size(nw, nh));

        Mat outImg = new Mat(dst.Height, dst.Width, MatType.CV_8UC3, padColor);
        Rect roi = new Rect(0, 0, nw, nh);
        resized.CopyTo(outImg[roi]);
        resized.Dispose();

        return (outImg, scale);
    }
}
