import numpy as np

class Reader:
    """
    Reader - Class đọc và parse file G4DCM (Geant4 DICOM format)
    
    Class này được thiết kế để đọc và xử lý các file G4DCM chứa thông tin về:
    - Thông tin vật liệu (materials) và ID tương ứng
    - Kích thước không gian 3D (voxel dimensions)
    - Các ma trận 3D: material, density, và structure
    - Thông tin về các cấu trúc giải phẫu (structure names)
    
    File G4DCM thường được sử dụng trong mô phỏng y học hạt nhân và xạ trị,
    chứa dữ liệu phantom CT được chuyển đổi thành định dạng voxel 3D.
    
    Attributes:
        materials (dict): Dictionary ánh xạ material_id -> material_name
        nx, ny, nz (int): Số lượng voxel theo các trục X, Y, Z
        x_bounds, y_bounds, z_bounds (list): Ranh giới không gian theo các trục
        material_matrix (numpy.ndarray): Ma trận 3D chứa ID vật liệu
        density_matrix (numpy.ndarray): Ma trận 3D chứa mật độ vật liệu
        structure_matrix (numpy.ndarray): Ma trận 3D chứa ID cấu trúc
        structure_names (dict): Dictionary ánh xạ structure_id -> structure_name
    
    Example:
        # Cách sử dụng cơ bản:
        reader = Reader()
        data = reader.read_file('phantom.g4dcm')
        reader.print_info()
        
        # Truy cập thông tin chi tiết:
        print(f"Dimensions: {data['dimensions']}")
        print(f"Materials: {data['materials']}")
        
        # Lấy kích thước voxel:
        dx, dy, dz = reader.get_voxel_size()
        print(f"Voxel size: {dx} x {dy} x {dz} mm³")
        
        # Truy cập dữ liệu tại vị trí cụ thể:
        material_id = data['material_matrix'][z, y, x]
        density = data['density_matrix'][z, y, x]
        structure_id = data['structure_matrix'][z, y, x]
        
        # Lấy tên vật liệu và cấu trúc:
        material_name = data['materials'][material_id]
        structure_name = data['structure_names'].get(structure_id, 'Unknown')
    
    Note:
        - Ma trận được lưu trữ theo thứ tự (z, y, x) - chú ý thứ tự index
        - File G4DCM phải tuân thủ đúng format: materials -> dimensions -> bounds -> matrices
        - Bounds được định nghĩa từ min đến max theo từng trục
        - Tất cả kích thước được tính bằng đơn vị mm
    
    Raises:
        FileNotFoundError: Khi file đầu vào không tồn tại
        ValueError: Khi format file không đúng hoặc dữ liệu không hợp lệ
        IndexError: Khi cấu trúc file không đúng định dạng expected
    
    Author: [Tên tác giả]
    Version: 1.0
    Since: 2024
    """
    
    def __init__(self):
        self.materials = {}
        self.nx = self.ny = self.nz = 0
        self.x_bounds = []
        self.y_bounds = []
        self.z_bounds = []
        self.material_matrix = None
        self.density_matrix = None
        self.structure_matrix = None
        self.structure_names = {}

    def read_file(self, filepath):
        """
        Đọc file G4DCM và parse dữ liệu

        Args:
            filepath (str): Đường dẫn đến file G4DCM

        Returns:
            dict: Dictionary chứa tất cả dữ liệu đã parse
        """
        with open(filepath, 'r') as file:
            lines = [line.strip() for line in file.readlines()]

        line_idx = 0

        # 1. Đọc số lượng vật liệu
        n_materials = int(lines[line_idx])
        line_idx += 1

        # 2. Đọc thông tin các vật liệu
        for i in range(n_materials):
            material_line = lines[line_idx].split(' ', 1)
            material_id = int(material_line[0])
            material_name = material_line[1].strip('"')
            self.materials[material_id] = material_name
            line_idx += 1

        # 3. Đọc kích thước voxel (NX, NY, NZ)
        dimensions = lines[line_idx].split()
        self.nx, self.ny, self.nz = int(dimensions[0]), int(dimensions[1]), int(dimensions[2])
        line_idx += 1

        # 4. Đọc kích thước không gian (bounds)
        x_bounds = list(map(float, lines[line_idx].split()))
        self.x_bounds = x_bounds
        line_idx += 1

        y_bounds = list(map(float, lines[line_idx].split()))
        self.y_bounds = y_bounds
        line_idx += 1

        z_bounds = list(map(float, lines[line_idx].split()))
        self.z_bounds = z_bounds
        line_idx += 1

        # 5. Đọc MATERIAL_MATRIX
        self.material_matrix = self._read_matrix(lines, line_idx)
        line_idx += self.nx * self.nz

        # 6. Đọc DENSITY_MATRIX
        self.density_matrix = self._read_matrix(lines, line_idx)
        line_idx += self.nx * self.nz

        # 7. Đọc STRUCTURE_MATRIX
        self.structure_matrix = self._read_matrix(lines, line_idx)
        line_idx += self.nx * self.nz

        # 8. Đọc structure names (nếu có)
        while line_idx < len(lines) and lines[line_idx]:
            structure_line = lines[line_idx].split(' ', 1)
            if len(structure_line) == 2:
                structure_id = int(structure_line[0])
                structure_name = structure_line[1]
                self.structure_names[structure_id] = structure_name
            line_idx += 1

        return self._get_data_dict()

    def _read_matrix(self, lines, start_idx):
        """
        Đọc ma trận 3D từ file theo format đã mô tả

        Args:
            lines (list): Danh sách các dòng trong file
            start_idx (int): Index bắt đầu đọc ma trận

        Returns:
            numpy.ndarray: Ma trận 3D với shape (nz, ny, nx)
        """
        matrix = []

        for z in range(self.nz):
            z_slice = []
            for y in range(self.ny):
                line_idx = start_idx + z * self.ny + y
                row_data = lines[line_idx].split()
                # Chuyển đổi thành số (int hoặc float)
                try:
                    row = [float(x) for x in row_data]
                except ValueError:
                    row = [int(x) for x in row_data]
                z_slice.append(row)
            matrix.append(z_slice)

        return np.array(matrix)

    def _get_data_dict(self):
        """
        Trả về dictionary chứa tất cả dữ liệu đã đọc
        """
        return {
            'materials': self.materials,
            'dimensions': {
                'nx': self.nx,
                'ny': self.ny,
                'nz': self.nz
            },
            'bounds': {
                'x': self.x_bounds,
                'y': self.y_bounds,
                'z': self.z_bounds
            },
            'material_matrix': self.material_matrix,
            'density_matrix': self.density_matrix,
            'structure_matrix': self.structure_matrix,
            'structure_names': self.structure_names
        }

    def print_info(self):
        """
        In thông tin tổng quan về file G4DCM đã đọc
        """
        print("=== G4DCM File Information ===")
        print(f"Materials ({len(self.materials)}):")
        for mat_id, mat_name in self.materials.items():
            print(f"  {mat_id}: {mat_name}")

        print(f"\nDimensions: {self.nx} x {self.ny} x {self.nz}")
        print(f"X bounds: {self.x_bounds[0]} to {self.x_bounds[1]} mm")
        print(f"Y bounds: {self.y_bounds[0]} to {self.y_bounds[1]} mm")
        print(f"Z bounds: {self.z_bounds[0]} to {self.z_bounds[1]} mm")

        print(f"\nMatrix shapes:")
        print(f"  Material matrix: {self.material_matrix.shape}")
        print(f"  Density matrix: {self.density_matrix.shape}")
        print(f"  Structure matrix: {self.structure_matrix.shape}")

        if self.structure_names:
            print(f"\nStructure names ({len(self.structure_names)}):")
            for struct_id, struct_name in self.structure_names.items():
                print(f"  {struct_id}: {struct_name}")

    def get_voxel_size(self):
        """
        Tính kích thước của mỗi voxel

        Returns:
            tuple: (dx, dy, dz) - kích thước voxel theo từng trục
        """
        dx = (self.x_bounds[1] - self.x_bounds[0]) / self.nx
        dy = (self.y_bounds[1] - self.y_bounds[0]) / self.ny
        dz = (self.z_bounds[1] - self.z_bounds[0]) / self.nz
        return dx, dy, dz