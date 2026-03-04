#include <windows.h>
#include <iostream>
#include <vector>
#include <cstdint>
#include <opencv2/opencv.hpp>
#include <io.h>
#include "match.h"
#include "train.h"
#include <chrono>
#include <algorithm> // For std::sort

using namespace std;
using namespace cv;

std::vector<cv::Mat> getImages(std::string folderpath, int* width, int* height, int* imageCount, int* outputLength)
{
    Mat map1 = imread(R"(D:\IMAGE\distortioncorrection\map\4P\map1_20.tiff)", cv::IMREAD_UNCHANGED);
    map1.convertTo(map1, CV_32F);
    std::vector<cv::Mat> channels1;
    cv::split(map1, channels1);
    Mat map2 = imread(R"(D:\IMAGE\distortioncorrection\map\4P\map2_20.tiff)", cv::IMREAD_UNCHANGED);
    map2.convertTo(map2, CV_32F);
    std::vector<cv::Mat> channels2;
    cv::split(map2, channels2);
    

    intptr_t handle;
    struct _finddata_t fileinfo;
    std::vector<std::string> image_names;
    std::vector<cv::Mat> images;

    std::string p;
    if ((handle = _findfirst(p.assign(folderpath).append("\\*").c_str(), &fileinfo)) == -1)
    {
        printf("文件夹为空。\n");
    }
    else {
        // 先收集所有文件名
        do {
            if (strcmp(fileinfo.name, ".") != 0 && strcmp(fileinfo.name, "..") != 0 && strcmp(fileinfo.name, "Thumbs.db") != 0) {
                std::string filename = p.assign(folderpath).append("\\").append(fileinfo.name);
                image_names.push_back(filename); // 只保存文件名
            }
        } while (_findnext(handle, &fileinfo) == 0);

        // 对文件名进行排序
        std::sort(image_names.begin(), image_names.end());

        // 按排序后的文件名加载图像
        for (const auto& filename : image_names) {
            cv::Mat image = cv::imread(filename);
            std::cout << filename << std::endl;
            if (image.empty()) {
                printf("无法加载图片：%s\n", filename.c_str());
                continue;
            }

            //remap(image, image, channels1[0], channels2[0], INTER_LINEAR);

            images.push_back(image);
            (*imageCount)++;
        }
    }

    if (*imageCount != 0) {
        *width = images[0].cols;
        *height = images[0].rows;
        *outputLength = images[0].total() * images[0].elemSize();
    }

    return images;
}
cv::Mat stitch(std::vector<cv::Mat> images)
{
    cv::Mat stitchImage = cv::Mat((_imgHforMatchSave - 2 * cutY) * Row, (_imgWforMatchSave - 2 * cutX) * Col, CV_8UC3, cv::Scalar(0, 0, 0));
    int tileW = _imgWforMatchSave - 2 * cutX;
    int tileH = _imgHforMatchSave - 2 * cutY;

    for (int r = 0; r < Row; r++)
    {
        for (int c = 0; c < Col; c++)
        {
            int idx = r * Col + c;
            cv::Rect tile{ int(cutX - LastCorArrayX[idx]), int(cutY - LastCorArrayY[idx]), tileW, tileH };
            images[idx](tile).copyTo(stitchImage(cv::Rect(tileW * c, tileH * r, tileW, tileH)));
            cv::Rect border(tileW * c + 40, tileH * r + 40, tileW - 80, tileH - 80);
            cv::rectangle(stitchImage, border, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        }
    }
    return stitchImage;
}

vector<Mat> toGray12or16(const vector<Mat>& images, int bit_depth)
{
    vector<Mat> out; out.reserve(images.size());

    double all = (bit_depth == 12) ? 4095.0 : 65535.0;
    double scale = all / 255.0;

    for (const auto& img : images)
    {
        CV_Assert(!img.empty() && img.type() == CV_8UC3);
        Mat gray8, gray16;
        cvtColor(img, gray8, COLOR_BGR2GRAY);
        gray8.convertTo(gray16, CV_16U, scale);
        out.push_back(gray16);
    }
    return out;
}

int main() {

    std::string folderpath = R"(\\192.168.10.101\生强共享目录\个人目录\黄家如文件夹\4P检验存档\Herkj-4A-F010-00AJ\图像\异常样本-小图-无网格\src)";//D:/IMAGE/stitch/2P/src/1；F:/src/250927/src/3
    folderpath = R"(D:\IMAGE\stitch\4P)";
    int W = 0, H = 0, imageCount = 0, outputLength = 0;
    Row = 21;// 12
    Col = 42;// 48
    XCount = Col;

    int total = Row * Col;    
    CorX_X_Dim.assign(total, 0);
    CorY_X_Dim.assign(total, 0);
    CorX_Y_Dim.assign(total, 0);
    CorY_Y_Dim.assign(total, 0);
    MatchratioX.assign(total, 0.0);
    MatchratioMinX.assign(total, 0.0);
    MatchratioY.assign(total, 0.0);
    MatchratioMinY.assign(total, 0.0);
    CorXarray.assign(total, 0.0);
    CorYarray.assign(total, 0.0);
    LastCorArrayX.assign(total, 0.0);
    LastCorArrayY.assign(total, 0.0);
    CorOk.assign(total, 0);
    CorCheckOk.assign(total, 0);
    // 每行一个累加槽
    AreaStartIndex.assign(Row, 0);
    AreaEndIndex.assign(Row, Col - 1);
    SumX_XDim.assign(Row, 0.0);
    SumY_XDim.assign(Row, 0.0);
    SumX_YDim.assign(Row, 0.0);
    SumY_YDim.assign(Row, 0.0);

    std::vector<cv::Mat> images = getImages(folderpath, &W, &H, &imageCount, &outputLength);
    //std::vector<cv::Mat> images;

    // 灰度图
    {
        /*vector<Mat> images12 = toGray12or16(images, 12);
        vector<Mat> prelineImages;
        vector<Mat> curlineImages;
        vector<Mat> thirdImages;
        prelineImages.assign(images12.begin(), images12.begin() + Col);
        //curlineImages.assign(images.begin() + Col, images.begin() + 2 * Col);

        auto start_total = std::chrono::high_resolution_clock::now();

        // 两行缓存
        for (int nextlineidx = 0; nextlineidx < Row; nextlineidx++)
        {
            int start = nextlineidx * Col;
            int end = std::min(start + Col, static_cast<int>(images12.size()));
            curlineImages.assign(images12.begin() + start, images12.begin() + end);
            match(curlineImages, prelineImages, nextlineidx);
            //directSelect(curlineImages, prelineImages, nextlineidx);
            prelineImages = curlineImages;
        }

        auto end_total = std::chrono::high_resolution_clock::now();
        auto duration_total = std::chrono::duration_cast<std::chrono::milliseconds>(end_total - start_total);
        std::cout << "整个循环总耗时: " << duration_total.count() << endl;
        cv::Mat stitchImage = stitch(images);
        pyrDown(stitchImage, stitchImage);
        cv::imwrite("F://stitchImageRect.png", stitchImage);*/
    }
    {
        //Mat img1 = imread(R"(\\192.168.10.101\生强共享目录\个人目录\黄家如文件夹\4P检验存档\Herkj-4A-F010-00AJ\图像\异常样本-小图-无网格\src\31_12_00_01.jpg)");
        //Mat img2 = imread(R"(\\192.168.10.101\生强共享目录\个人目录\黄家如文件夹\4P检验存档\Herkj-4A-F010-00AJ\图像\异常样本-小图-无网格\src\31_13_00_01.jpg)");
        //W = img1.cols, H = img1.rows;
        //int matchdevide = 1;

        ///*cv::Rect sourceRec{
        //W - cutX - matchW_X_Dim / 2 - corrangeXDir_X,
        //(H - matchH_X_Dim) / 2 - corrangeXDir_Y,
        //matchW_X_Dim + corrangeXDir_X * 2,
        //matchH_X_Dim + corrangeXDir_Y * 2
        //};

        //cv::Rect templateRecI{
        //    cutX - matchW_X_Dim / 2,
        //    (H - matchH_X_Dim) / 2,
        //    matchW_X_Dim,
        //    matchH_X_Dim
        //};*/

        ///*cv::Rect sourceRec(
        //    (W - matchW_Y_Dim) / 2 - corrangeYDir_X,
        //    H - cutY - matchH_Y_Dim / 2 - corrangeYDir_Y,
        //    matchW_Y_Dim + corrangeYDir_X * 2,
        //    matchH_Y_Dim + corrangeYDir_Y * 2);

        //cv::Rect templateRecI(
        //    (W - matchW_Y_Dim) / 2,
        //    cutY - matchH_Y_Dim / 2,
        //    matchW_Y_Dim,
        //    matchH_Y_Dim);*/

        //
        ///*Mat a = img1(sourceRec);
        //Mat b = img2(templateRecI);
        //
        //double matchrate = 0, matchratioMinX = 0;
        //cv::Point minpt{ 0,0 };
        //float non_zero_rate = 0.0;
        //matchopencv_rgb(
        //    img1.data, img2.data,
        //    W, H, W, H,
        //    sourceRec, templateRecI,
        //    &matchrate, &matchratioMinX,
        //    matchratioMinTre_XDir,
        //    &minpt
        //    ,non_zero_rate, false, false, 8
        //);

        //std::cout << "matchrate(minVal): " << matchrate
        //    << "  matchratioMinX: " << matchratioMinX
        //    << "  minpt=(" << minpt.x << "," << minpt.y << ")\n";*/

        //for (int m = 0; m < matchdevide; m++) {
        //    cv::Point minpoint(0, 0);

        //    // 计算每个子区域的位置
        //    cv::Rect sourceRec(
        //        W - cutX - matchW_X_Dim / 2 - corrangeXDir_X,
        //        (H - matchH_X_Dim) / 2 - corrangeXDir_Y + m * (matchH_X_Dim / matchdevide),
        //        matchW_X_Dim + corrangeXDir_X * 2,
        //        matchH_X_Dim / matchdevide + corrangeXDir_Y * 2
        //    );

        //    cv::Rect templateRecI(
        //        cutX - matchW_X_Dim / 2,
        //        (H - matchH_X_Dim) / 2 + m * (matchH_X_Dim / matchdevide),
        //        matchW_X_Dim,
        //        matchH_X_Dim / matchdevide
        //    );

        //    // 从图像中裁剪出源图像和模板图像
        //    Mat e = img1(sourceRec);
        //    Mat f = img2(templateRecI);

        //    // 匹配结果
        //    double matchrate = 0, matchratioMinX = 0;
        //    float non_zero_rate = 0.0;

        //    // 调用匹配函数
        //    matchopencv_rgb(
        //        img1.data, img2.data,
        //        W, H, W, H,
        //        sourceRec, templateRecI,
        //        &matchrate, &matchratioMinX,
        //        matchratioMinTre_XDir,
        //        &minpoint,
        //        non_zero_rate, false, false, 8
        //    );

        //    // 存储匹配结果
        //    cout << "matchrate(minVal): " << matchrate
        //        << "  matchratioMinX: " << matchratioMinX
        //        << "  minpt=(" << minpoint.x << "," << minpoint.y << ")\n";

        //    // 你可以在这里添加更多的条件来判断匹配是否有效
        //    if (matchrate > matchthreshold_XDir || matchratioMinX > matchratioMinTre_XDir) {
        //        // 如果匹配不满足条件，跳出循环或处理错误
        //        break;
        //    }
        //}

        //return 0;
    }
    
    {
        
        //// 3) 准备两张 BGR 图像数据（用 vector 存）
        //const size_t imgBytes = static_cast<size_t>(W) * H * 3;
    
        //// 4) 设定 ROI（演示用：模板 ROI 居中，搜索 ROI 稍大一点）
        //cv::Rect sourceRec{
        //W - cutX - matchW_X_Dim / 2 - corrangeXDir_X,
        //(H - matchH_X_Dim) / 2 - corrangeXDir_Y,
        //matchW_X_Dim + corrangeXDir_X * 2,
        //matchH_X_Dim + corrangeXDir_Y * 2
        //};

        //cv::Rect templateRecI{
        //    cutX - matchW_X_Dim / 2,
        //    (H - matchH_X_Dim) / 2,
        //    matchW_X_Dim,
        //    matchH_X_Dim
        //};

        //cv::Mat yuv_a, yuv_b;

        //// 将 RGB 图像转换为 YUV 图像
        //cv::cvtColor(images[10], yuv_a, cv::COLOR_BGR2YUV_I420);
        //cv::cvtColor(images[11], yuv_b, cv::COLOR_BGR2YUV_I420);

        //// 提取 Y, U, V 通道
        //// 处理 a 图像
        //cv::Mat y_a = cv::Mat(H,
        //   W, CV_8UC1,
        //    yuv_a.data); // Y 通道
        //
        //// 处理 b 图像（模板）
        //cv::Mat y_b = cv::Mat(H,
        //    W, CV_8UC1,
        //    yuv_b.data); // Y 通道
        //
        ///**imwrite("F://y_a.jpg", y_a);
        //imwrite("F://y_b.jpg", y_b);**/
        ///**cv::Mat a = images[0](sourceRec);
        //cv::Mat b = images[1](templateRecI);
        //cv::Mat a = y_a(sourceRec);
        //cv::Mat b = y_b(templateRecI);**/
        //cv::Mat a, b;
        //a = imread("F:/10_05_00_01.jpg");
        //b = imread("F:/10_06_00_01.jpg");
        //cv::cvtColor(a, a, cv::COLOR_BGR2GRAY);
        //cv::cvtColor(b, b, cv::COLOR_BGR2GRAY);
        ///**cv::cvtColor(images[10], a, cv::COLOR_BGR2GRAY);
        //cv::cvtColor(images[11], b, cv::COLOR_BGR2GRAY);**/

        //double matchrate = 0, matchratioMinX = 0;
        //cv::Point minpt{ 0,0 };
        //float non_zero_rate = 0.0;
        //matchopencv_rgb(
        //    a.data, b.data,
        //    W, H, W, H,
        //    sourceRec, templateRecI,
        //    &matchrate, &matchratioMinX,
        //    matchratioMinTre_XDir,
        //    &minpt
        //    ,non_zero_rate, true, false, 8
        //);

        //std::cout << "matchrate(minVal): " << matchrate
        //    << "  matchratioMinX: " << matchratioMinX
        //    << "  minpt=(" << minpt.x << "," << minpt.y << ")\n";

        //return 0;
        
    }
    {
        vector<Mat> prelineImages;
        vector<Mat> curlineImages;
        vector<Mat> thirdImages;
        prelineImages.assign(images.begin(), images.begin() + Col);
        //curlineImages.assign(images.begin() + Col, images.begin() + 2 * Col);

        auto start_total = std::chrono::high_resolution_clock::now();

        // 两行缓存
        for (int nextlineidx = 0; nextlineidx < Row; nextlineidx++)
        {
            int start = nextlineidx * Col;
            int end = std::min(start + Col, static_cast<int>(images.size()));
            curlineImages.assign(images.begin() + start, images.begin() + end);
            //match(curlineImages, prelineImages, nextlineidx);
            directSelect(curlineImages, prelineImages, nextlineidx);
            prelineImages = curlineImages;
        }

        auto end_total = std::chrono::high_resolution_clock::now();
        auto duration_total = std::chrono::duration_cast<std::chrono::milliseconds>(end_total - start_total);
        std::cout << "整个循环总耗时: " << duration_total.count() << endl;

        // 三行缓存
        /*for (int thirdlineidx = 2; thirdlineidx < Row; thirdlineidx++)
        {         
            int start = thirdlineidx * Col;
            int end = std::min(start + Col, static_cast<int>(images.size()));
            thirdImages.assign(images.begin() + start, images.begin() + end);
            match2Rows(curlineImages, prelineImages, thirdlineidx - 1);
            match2Rows(thirdImages, curlineImages, thirdlineidx);
            select3Rows(thirdlineidx);
            prelineImages = curlineImages;
            curlineImages = thirdImages;
        }*/
        cv::Mat stitchImage = stitch(images);
        std::cout << stitchImage.rows << endl;
        cv::Mat stitchImage1;
        pyrDown(stitchImage, stitchImage1);
        cv::imwrite("F://stitchImageRect.png", stitchImage);
        
    //    std::vector<int> p = {
    //cv::IMWRITE_TIFF_COMPRESSION, 1 /*LZW:1, NONE:0, DEFLATE:32946(有的OpenCV不支持宏)*/
    //    };
    //    cv::imwrite("F\\stitchImage.tif", stitchImage, p);
        
        return 0;
    }
    {
        /*int rows = 9, cols = 33;
        vector<vector<double>> offsets;
        offsets.push_back(vector<double>{0, 0});
        int overlap_h = 384;
        int overlap_w = 384;
        int nr_dim = 2;

        vector<vector<int>>contig_turple1;
        vector<double>P1;
        vector<double>covs1;
        vector<vector<double>> offset;

        for (int i = 0; i < rows - 1; i++)
        {
            std::vector<Mat> imagesRows2;
            vector<vector<int>>contig_turple;
            vector<double>P;
            vector<double>covs;

            if (i != 0)
            {
                for (int j = 0; j < cols * 2; j++)
                    imagesRows2.push_back(images[i * cols + j]);
                for_each(offset.begin() + 1, offset.begin() + cols + 1, [&](const vector<double>& elem) {
                    offsets.push_back(elem);
                    });
                for (int j = cols + 1; j < offset.size(); j++)
                {
                    P.push_back(offset[j][0]);
                    P.push_back(offset[j][1]);
                    covs.push_back(0.5);
                    contig_turple.push_back(vector<int>{j - cols - 1, j - cols});
                }
                GetPairs(imagesRows2, contig_turple, P, covs, 2, cols, overlap_h, overlap_w, false);
                cout << "contig_turple:" << endl;
                for (size_t i = 0; i < contig_turple1.size(); ++i) {
                    cout << "contig_turple:" << contig_turple[i][0] << " " << contig_turple[i][1] << " ";
                    cout << endl;
                    cout << "p:" << P[2 * i] << " " << P[2 * i + 1] << " ";
                    cout << endl;
                    cout << "covs:" << covs[i] << " ";
                    cout << endl;
                }
                offset = globalOptimize(2, cols, contig_turple, P, covs, nr_dim, false);
                for (size_t i = 0; i < offset.size(); ++i) {
                    for (size_t j = 0; j < offset[i].size(); ++j) {
                        cout << offset[i][j] << " ";
                    }
                    cout << endl;  // 每打印完一行换行
                }
            }
            else
            {
                for (int j = 0; j < cols * 2; j++)
                    imagesRows2.push_back(images[i * cols + j]);
                GetPairs(imagesRows2, contig_turple1, P1, covs1, 2, cols, overlap_h, overlap_w, true);
                cout << "contig_turple1:" << endl;
                for (size_t i = 0; i < contig_turple1.size(); ++i) {
                    cout << "contig_turple1:" << contig_turple1[i][0] << " " << contig_turple1[i][1] << " ";
                    cout << endl;
                    cout << "p1:" << P1[2 * i] << " " << P1[2 * i + 1] << " ";
                    cout << endl;
                    cout << "covs1:" << covs1[i] << " ";
                    cout << endl;
                }
                offset = globalOptimize(2, cols, contig_turple1, P1, covs1, nr_dim, true);
                for (size_t i = 0; i < offset.size(); ++i) {
                    for (size_t j = 0; j < offset[i].size(); ++j) {
                        cout << offset[i][j] << " ";
                    }
                    cout << endl;  // 每打印完一行换行
                }
            }
        }

        for_each(offset.begin() + 1, offset.end(), [&](const vector<double>& elem) {
            offsets.push_back(elem);
            });

        for (size_t i = 0; i < offsets.size(); ++i) {
            for (size_t j = 0; j < offsets[i].size(); ++j) {
                cout << offsets[i][j] << " ";
            }
            cout << endl;  // 每打印完一行换行
        }

        stitchTrain(images, offsets, overlap_w, overlap_h, rows, cols);
        return 0;*/
    }

}
