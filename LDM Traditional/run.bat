@echo off
echo ========================================
echo LDM 医学图像生成与隐私保护项目
echo ========================================
echo.

echo [1] 快速演示 (推荐新手)
echo [2] 生成示例数据集
echo [3] 运行测试套件
echo [4] 完整训练流程
echo [5] 仅生成图像
echo [6] 仅评估模型
echo [7] 退出
echo.

set /p choice="请选择操作 (1-7): "

if "%choice%"=="1" (
    echo.
    echo 运行快速演示...
    python demo.py
) else if "%choice%"=="2" (
    echo.
    echo 生成示例数据集...
    python test.py --generate_data --num_samples 100
) else if "%choice%"=="3" (
    echo.
    echo 运行测试套件...
    python test.py --test
) else if "%choice%"=="4" (
    echo.
    echo 运行完整训练流程...
    python main.py --mode all
) else if "%choice%"=="5" (
    echo.
    echo 生成图像...
    set /p checkpoint="请输入checkpoint路径: "
    python main.py --mode generate --checkpoint %checkpoint%
) else if "%choice%"=="6" (
    echo.
    echo 评估模型...
    set /p checkpoint="请输入checkpoint路径: "
    python main.py --mode evaluate --checkpoint %checkpoint%
) else if "%choice%"=="7" (
    echo.
    echo 退出...
    exit
) else (
    echo.
    echo 无效选择，请重新运行脚本。
)

echo.
echo 操作完成！
pause